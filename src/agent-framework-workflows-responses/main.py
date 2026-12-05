"""Fit Score Review Panel - input check + group chat orchestration.

Workflow graph:

    INPUT (Resume + JD)
      -> InputValidator                     [function executor: checks for RESUME + JOB DESCRIPTION]
           missing -> asks the user to resubmit and ends the run (no model calls)
           ok      -> FitScoreReviewPanel   [group chat, run as a sub-workflow]
                        Orchestrator picks: Matcher <-> Skeptic <-> Advocate -> HiringManager
      -> ClosePanel                         [function executor: shows the Orchestrator's closing message]

Every node's output is shown to the user as:

    (two blank lines)
    #####Name#####
    <output>

The banner is added in code, so the agent instructions don't ask the model to print its name.
The Orchestrator's speaker choice (and its reason) is shown as an #####Orchestrator##### block
right before the panelist it selected.
"""

import logging
import os
import re
from collections.abc import Callable
from typing import Any, Never

from agent_framework import (
    Agent,
    AgentExecutor,
    AgentExecutorResponse,
    AgentResponse,
    AgentResponseUpdate,
    Message,
    WorkflowBuilder,
    WorkflowContext,
    WorkflowExecutor,
    executor,
    handler,
)
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import AgentOrchestrationOutput, GroupChatBuilder
from agent_framework_foundry_hosting import ResponsesHostServer
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv
from pydantic import ValidationError

logger = logging.getLogger("fit-score-review-panel")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

load_dotenv(override=True)

# Normal run is 7 turns (Matcher, Skeptic, Advocate, Matcher, Skeptic, Advocate, HiringManager);
# the extra rounds leave room for a retry so HiringManager isn't cut off.
MAX_PANEL_ROUNDS = 10

# Node names. Agent executors default to the agent's name, and the Orchestrator refers to
# participants by these exact names, so keep them in one place.
INPUT_VALIDATOR_ID = "InputValidator"
PANEL_ID = "FitScoreReviewPanel"
CLOSE_PANEL_ID = "ClosePanel"
MATCHER_ID = "Matcher"
SKEPTIC_ID = "Skeptic"
ADVOCATE_ID = "Advocate"
HIRING_MANAGER_ID = "HiringManager"
ORCHESTRATOR_ID = "Orchestrator"

RESUBMIT_FORMAT_HINT = (
    "Please resubmit one message in this format:\n\n"
    "RESUME:\n<paste the resume here>\n\n"
    "JOB DESCRIPTION:\n<paste the job description here>"
)

# The workflow adds a #####Name##### banner to every response, so agents must not add their own.
NO_NAME_HEADER_RULE = (
    "Do not start your response with your name, a role label, or a title banner; "
    "the workflow adds your name automatically. Start directly with the content."
)

# Sent to a panelist that the Orchestrator selects twice in a row (it has no new messages).
CONTINUE_PROMPT = (
    "The moderator has asked you to speak again. Continue your role based on the conversation "
    "so far. If your previous response was empty or incomplete, provide it now."
)

MATCHER_INSTRUCTIONS = f"""\
You are the Matcher on a Fit Score Review Panel.
The user message contains a RESUME and a JOB DESCRIPTION.

{NO_NAME_HEADER_RULE}

On your FIRST turn, produce a concise fit report with:
- Fit score out of 100 and a compact breakdown: Required Skills 40,
  Experience 25, Certifications 15, Preferred Skills 10, Domain Alignment 10.
- Up to 3 strongest matches and up to 5 most important gaps.
- Partial matches only when relevant, clearly separate from missing skills.
- One short experience/certification note only if it affects the score.

On later turns, address only the Skeptic's and Advocate's specific feedback.
Revise the score/report only when their evidence warrants it, and briefly list
what changed. Do not repeat unchanged sections.

Keep the entire response under 200 words. Use compact bullets, avoid lengthy
explanations, and cite resume/JD evidence briefly. Never invent skills or
experience.
"""

SKEPTIC_INSTRUCTIONS = f"""\
You are the Skeptic and Bias Checker on a Fit Score Review Panel.
Review the Matcher's latest fit report.

{NO_NAME_HEADER_RULE}

- Challenge claims not backed by explicit resume evidence.
- Flag inflated "partial matches" and overstated experience (e.g. years claimed vs shown).
- Flag potential bias: penalizing career gaps, non-traditional titles, education pedigree,
  or anything unrelated to the JD requirements.
- Suggest concrete score adjustments (e.g. "Experience 20 -> 16 because ...").

Be concise: bullet points only. If you have no further objections, say "No objections."
"""

ADVOCATE_INSTRUCTIONS = f"""\
You are the Candidate Advocate on a Fit Score Review Panel.
Review the Matcher's latest fit report.

{NO_NAME_HEADER_RULE}

- Identify transferable skills the Matcher missed or undervalued
  (e.g. AWS -> Azure, Kubernetes -> container orchestration, team lead -> stakeholder management).
- Point to specific resume evidence for every argument.
- Do not exaggerate; argue only what the resume supports.
- Suggest concrete score adjustments.

Be concise: bullet points only. If you have no further points, say "No further points."
"""

HIRING_MANAGER_INSTRUCTIONS = f"""\
You are the Hiring Manager persona on a Fit Score Review Panel.
You evaluate fit; you do NOT make a hire/no-hire decision.

{NO_NAME_HEADER_RULE}

- Weigh the Skeptic's and Advocate's arguments against what the role truly needs.
- Separate true must-haves from nice-to-haves in the JD.
- When the panel has converged, output:
  "FINAL FIT SCORE: <score>/100" followed by a 2-3 sentence rationale and
  the final Missing Skills list (this feeds upskilling roadmap planning).
"""

# Input checking is done in code by InputValidator before this agent ever runs,
# so the Orchestrator no longer needs a "missing resume/JD" rule.
ORCHESTRATOR_INSTRUCTIONS = """\
You moderate a Fit Score Review Panel that evaluates how well a resume matches a job description.

Participants:
- Matcher: produces and revises the fit report.
- Skeptic: challenges weak evidence and flags bias.
- Advocate: surfaces missed transferable skills.
- HiringManager: weighs arguments and declares the final fit score.

Guidelines:
- Always start with Matcher.
- Require both Skeptic and Advocate to provide at least one substantive response
  reviewing the report before the conversation can terminate.
- Do not count an empty response as a contribution; if either response is empty,
  select that participant again.
- Otherwise, avoid selecting the same participant twice in a row.
- Send the conversation back to Matcher to revise when either suggested score changes.
- After the Matcher revises, give Skeptic and Advocate one more turn each to confirm or
  challenge the revision, then call HiringManager. Do not start another revision cycle;
  HiringManager weighs any remaining objections.
- Terminate only after HiringManager has stated "FINAL FIT SCORE".
- Your "reason" is shown to the user before each turn: keep it to one short sentence
  explaining why that participant should speak next.
- When terminating, set final_message to one or two sentences that close the panel
  (for example, the final score and how many revisions it took). Do not repeat the full
  report, and do not add a name header; the workflow adds it.
"""


# --- Named output for every node ----------------------------------------------------


def format_named_output(name: str, body: str) -> str:
    """Prefix a node's output with two line breaks and a #####Name##### banner."""
    block = f"\n\n#####{name}#####\n\n{body.strip()}"
    # Also print to the console/log so the demo terminal shows each node's output.
    logger.info("Output from %s:%s", name, block)
    return block


# --- Orchestrator decisions -----------------------------------------------------------
# Before every turn, group chat asks the Orchestrator agent for a structured decision
# (AgentOrchestrationOutput: terminate, reason, next_speaker, final_message) and uses it for
# routing only. We record each decision so it can be shown to the user.


class OrchestratorDecisionLog:
    """Holds the Orchestrator's latest speaker choice until the chosen panelist shows its turn."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear state at the start of each run."""
        self.round = 0
        self._pending_note: str | None = None
        self.closing_reason: str | None = None

    def record(self, decision: AgentOrchestrationOutput) -> None:
        """Store one decision: either the next speaker or the reason for ending the panel."""
        self.round += 1
        if decision.terminate:
            self.closing_reason = decision.reason
            self._pending_note = None
            logger.info("Orchestrator round %d: terminate (%s)", self.round, decision.reason)
        else:
            self._pending_note = (
                f"Round {self.round}: {decision.next_speaker}, you're up.\nReason: {decision.reason}"
            )
            logger.info("Orchestrator round %d: next speaker %s", self.round, decision.next_speaker)

    def pop_pending_note(self) -> str | None:
        """Return and clear the note for the panelist that is about to speak."""
        note, self._pending_note = self._pending_note, None
        return note


def _parse_decision(response: AgentResponse) -> AgentOrchestrationOutput | None:
    """Read the Orchestrator's structured decision from its response (None if unreadable)."""
    try:
        value = response.value
    except Exception:
        value = None
    if isinstance(value, AgentOrchestrationOutput):
        return value
    try:
        return AgentOrchestrationOutput.model_validate_json(response.text)
    except ValidationError:
        return None


class DecisionRecordingAgent(Agent):
    """Orchestrator agent that records each decision it makes; behavior is otherwise unchanged."""

    def __init__(self, *, decisions: OrchestratorDecisionLog, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._decisions = decisions

    def run(self, messages: Any = None, *, stream: bool = False, **kwargs: Any) -> Any:
        result = super().run(messages, stream=stream, **kwargs)
        # Group chat always calls the Orchestrator in non-streaming mode.
        return result if stream else self._record(result)

    async def _record(self, pending: Any) -> AgentResponse:
        response = await pending
        decision = _parse_decision(response)
        if decision is not None:
            self._decisions.record(decision)
        return response


class _NamedOutputContext:
    """Thin wrapper around WorkflowContext that adds the name banner to the agent's output.

    Every other call (send_message, get_state, ...) is forwarded unchanged, so the
    Orchestrator still receives the agent's original response for the conversation.
    """

    def __init__(
        self,
        ctx: WorkflowContext[Any, Any],
        name: str,
        formatter: Callable[[str], str],
        prefix: str = "",
    ) -> None:
        self._ctx = ctx
        self._name = name
        self._formatter = formatter
        self._prefix = prefix

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._ctx, attr)

    def is_streaming(self) -> bool:
        # Emit each agent's output as one complete block so the banner sits on top of it.
        return False

    async def yield_output(self, output: Any) -> None:
        if isinstance(output, AgentResponse):
            # prefix = the Orchestrator's note that selected this panelist (if any), so the
            # two blocks always appear together and in the right order.
            output = self._prefix + format_named_output(self._name, self._formatter(output.text))
        await self._ctx.yield_output(output)


class NamedOutputAgentExecutor(AgentExecutor):
    """AgentExecutor whose output to the user is prefixed with a #####AgentName##### banner.

    Group chat treats any AgentExecutor (including this subclass) as a normal agent participant.
    """

    def __init__(
        self,
        agent: Agent,
        *,
        decisions: OrchestratorDecisionLog,
        output_formatter: Callable[[str], str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(agent, **kwargs)
        self._decisions = decisions
        self._output_formatter = output_formatter or (lambda text: text)

    async def _run_agent_and_emit(
        self, ctx: WorkflowContext[AgentExecutorResponse, AgentResponse | AgentResponseUpdate]
    ) -> None:
        # Group chat only sends a participant the messages it hasn't seen, and the cache is cleared
        # after each turn. If the Orchestrator picks the same participant twice in a row, the cache
        # is empty and the model call fails ("Messages are required"). Add a short continue prompt;
        # the agent's session still holds the earlier conversation.
        if not self._cache:
            logger.info("%s: selected again with no new messages; adding a continue prompt.", self.id)
            self._cache.append(Message("user", contents=[CONTINUE_PROMPT]))

        # Every AgentExecutor handler funnels through this method, so wrapping ctx here
        # adds the banner no matter which message started the agent.
        note = self._decisions.pop_pending_note()
        prefix = format_named_output(ORCHESTRATOR_ID, note) if note else ""
        named_ctx = _NamedOutputContext(ctx, self.id, self._output_formatter, prefix)
        await super()._run_agent_and_emit(named_ctx)  # type: ignore[arg-type]


# --- InputValidator (function executor) ---------------------------------------------

# Matches section markers at the start of a line, e.g. "RESUME:", "**Job Description:**", "jd:".
_SECTION_MARKER = re.compile(
    r"^[ \t>#*_-]*(?P<label>resume|cv|curriculum[ \t]+vitae|job[ \t_-]*description|jd)[ \t*_]*:[ \t*_]*",
    re.IGNORECASE | re.MULTILINE,
)


def split_resume_and_jd(text: str) -> tuple[str, str]:
    """Split raw input into (resume, job_description) using RESUME:/JOB DESCRIPTION: markers.

    If no markers are present, the whole text is treated as the resume, so a missing JD is reported.
    """
    matches = list(_SECTION_MARKER.finditer(text))
    if not matches:
        return text.strip(), ""

    resume_parts: list[str] = []
    jd_parts: list[str] = []
    for i, match in enumerate(matches):
        # A section's body runs from the end of its marker to the start of the next marker.
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        # Normalize "Job Description" / "job_description" / "JD" to one key before sorting.
        label = re.sub(r"[\s_-]+", "", match.group("label").lower())
        (jd_parts if label in {"jobdescription", "jd"} else resume_parts).append(body)

    return "\n\n".join(p for p in resume_parts if p), "\n\n".join(p for p in jd_parts if p)


async def validate_input(messages: list[Message], ctx: WorkflowContext[str, str]) -> None:
    """Check the input has both a resume and a JD before any model is called."""
    # Use the latest non-empty user message as the input.
    text = next((m.text for m in reversed(messages) if m.text and m.text.strip()), "")
    resume, job_description = split_resume_and_jd(text)

    missing = [name for name, value in (("resume", resume), ("job description", job_description)) if not value]
    if missing:
        # Early exit: nothing is sent to the panel, so no agent (or Orchestrator) runs.
        logger.info("InputValidator: missing %s - asking the user to resubmit.", " and ".join(missing))
        await ctx.yield_output(
            format_named_output(
                INPUT_VALIDATOR_ID,
                f"I couldn't find the {' and the '.join(missing)} in your message. {RESUBMIT_FORMAT_HINT}",
            )
        )
        return

    await ctx.yield_output(
        format_named_output(
            INPUT_VALIDATOR_ID,
            f"Input verified: found a resume ({len(resume.split())} words) and a job description "
            f"({len(job_description.split())} words). Starting the Fit Score Review Panel.",
        )
    )
    # Send a clean, consistently labeled task to the panel.
    await ctx.send_message(f"RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{job_description}")


# --- ClosePanel (function executor) -------------------------------------------------


def make_close_panel(get_decisions: Callable[[], "OrchestratorDecisionLog"]) -> Any:
    """Create the ClosePanel executor. get_decisions returns the current run's decision log."""

    async def close_panel(
        result: AgentResponse | AgentResponseUpdate | list[Message], ctx: WorkflowContext[Never, str]
    ) -> None:
        """Show the Orchestrator's closing message (or the max-rounds notice) under its own name."""
        if isinstance(result, list):
            text = "\n".join(m.text for m in result if m.role == "assistant" and m.text)
        else:
            text = result.text
        text = text or "The panel has finished."
        # Add the Orchestrator's recorded reason for ending (absent if max rounds forced the stop).
        closing_reason = get_decisions().closing_reason
        if closing_reason:
            text += f"\nReason: {closing_reason}"
        await ctx.yield_output(format_named_output(ORCHESTRATOR_ID, text))

    return executor(id=CLOSE_PANEL_ID)(close_panel)


def build_panel(client: FoundryChatClient) -> tuple[Any, OrchestratorDecisionLog]:
    """Build a brand-new group chat (agents, sessions, round counter) and its decision log."""
    decisions = OrchestratorDecisionLog()

    # Panel agents. The description tells the Orchestrator what each participant does.
    matcher = Agent(
        client=client,
        name=MATCHER_ID,
        description="Produces and revises the evidence-based resume-to-JD fit report.",
        instructions=MATCHER_INSTRUCTIONS,
    )
    skeptic = Agent(
        client=client,
        name=SKEPTIC_ID,
        description="Challenges unsupported claims and flags bias in the fit report.",
        instructions=SKEPTIC_INSTRUCTIONS,
    )
    advocate = Agent(
        client=client,
        name=ADVOCATE_ID,
        description="Surfaces transferable skills the Matcher missed or undervalued.",
        instructions=ADVOCATE_INSTRUCTIONS,
    )
    hiring_manager = Agent(
        client=client,
        name=HIRING_MANAGER_ID,
        description="Weighs the panel's arguments and declares the final fit score.",
        instructions=HIRING_MANAGER_INSTRUCTIONS,
    )

    # DecisionRecordingAgent = a normal Agent that also records each speaker choice for display.
    orchestrator_agent = DecisionRecordingAgent(
        decisions=decisions,
        client=client,
        name=ORCHESTRATOR_ID,
        description="Moderates the Fit Score Review Panel by selecting the next speaker.",
        instructions=ORCHESTRATOR_INSTRUCTIONS,
    )

    # Wrap each panelist so its output is shown under a #####Name##### banner.
    panelists = [
        NamedOutputAgentExecutor(agent, decisions=decisions)
        for agent in (matcher, skeptic, advocate, hiring_manager)
    ]

    # The group chat itself. intermediate_output_from surfaces each panelist's turn to the user.
    panel_workflow = GroupChatBuilder(
        name=PANEL_ID,
        participants=panelists,
        orchestrator_agent=orchestrator_agent,
        # Hard stop in case the orchestrator never reaches consensus
        max_rounds=MAX_PANEL_ROUNDS,
        intermediate_output_from=panelists,
    ).build()
    return panel_workflow, decisions


class FreshPanelExecutor(WorkflowExecutor):
    """Runs the group chat as a sub-workflow, rebuilding it for every run.

    The group chat keeps its round counter, conversation, and agent sessions in memory, and the
    hosted workflow is reused across requests. Without a rebuild, the next candidate would start
    mid-way through the previous panel (and hit max_rounds almost immediately).
    """

    def __init__(self, panel_factory: Callable[[], tuple[Any, OrchestratorDecisionLog]], id: str) -> None:
        workflow, decisions = panel_factory()
        super().__init__(workflow, id=id)
        self._panel_factory = panel_factory
        self.decisions = decisions

    @handler
    async def process_workflow(self, input_data: object, ctx: WorkflowContext[Any, Any]) -> None:
        """Start a fresh panel for this input, then run it like a normal sub-workflow."""
        self.workflow, self.decisions = self._panel_factory()
        await super().process_workflow(input_data, ctx)


def build_workflow_agent() -> Any:
    """Build the outer workflow: InputValidator -> FitScoreReviewPanel -> ClosePanel."""
    # 1) One shared Foundry model client for every agent (auth via DefaultAzureCredential).
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        credential=DefaultAzureCredential(),
    )

    # 2) The panel runs as a sub-workflow and is rebuilt for every run (see FreshPanelExecutor).
    # Panelists' outputs bubble up automatically; the Orchestrator's closing message goes to ClosePanel.
    panel_executor = FreshPanelExecutor(lambda: build_panel(client), id=PANEL_ID)
    # InputValidator and ClosePanel keep no state between runs, so they are built once.
    input_validator = executor(id=INPUT_VALIDATOR_ID)(validate_input)
    close_panel = make_close_panel(lambda: panel_executor.decisions)

    # 3) Wire the outer workflow: InputValidator runs first; only valid input reaches the panel.
    return (
        WorkflowBuilder(
            start_executor=input_validator,
            output_executors=[input_validator, close_panel],
        )
        .add_edge(input_validator, panel_executor)
        .add_edge(panel_executor, close_panel)
        .build()
        .as_agent()
    )


def main() -> None:
    """Build the input check + Fit Score Review Panel and host it on Foundry."""
    workflow_agent = build_workflow_agent()

    logger.info(
        "Workflow graph: %s -> %s [group chat: %s, %s, %s, %s; moderated by %s, max %d rounds] -> %s",
        INPUT_VALIDATOR_ID, PANEL_ID, MATCHER_ID, SKEPTIC_ID, ADVOCATE_ID, HIRING_MANAGER_ID,
        ORCHESTRATOR_ID, MAX_PANEL_ROUNDS, CLOSE_PANEL_ID,
    )

    # Host on Foundry: serves the OpenAI Responses protocol (locally on http://localhost:8088).
    server = ResponsesHostServer(workflow_agent)
    server.run()


if __name__ == "__main__":
    main()