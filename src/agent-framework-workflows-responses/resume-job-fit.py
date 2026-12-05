"""Resume Job-Fit workflow (Microsoft Agent Framework + Microsoft Foundry).

Workflow graph (every box is an executor, every arrow is an edge):

    INPUT (Resume + JD)
      -> Splitter                                  [function executor]
      -> FAN-OUT (parallel):
           ResumeParser | JobDescriptionAgent | TransferableSkillsAgent   [agents]
      -> FAN-IN -> MatchingAgent                   [agent, structured FitReport output]
      -> Fit gate (conditional edges on fit_score):
           score >= FIT_THRESHOLD -> GapAnalyzer   [agent + Learn MCP tool]
           score <  FIT_THRESHOLD -> ReturnFitReport [function executor]

The workflow is exposed as an agent and hosted on Foundry with ResponsesHostServer.
"""

import json
import logging
import os
import re
from collections.abc import Callable
from typing import Any, Never

from agent_framework import (
    Agent,
    AgentExecutor,
    AgentExecutorRequest,
    AgentExecutorResponse,
    AgentResponse,
    AgentResponseUpdate,
    Message,
    WorkflowBuilder,
    WorkflowContext,
    executor,
    handler,
    tool,
)
from agent_framework.foundry import FoundryChatClient
from agent_framework_foundry_hosting import ResponsesHostServer
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("resume-job-fit")
logging.basicConfig(level=logging.INFO,format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Load environment variables from .env file (override=True ensures .env wins over shell vars)
load_dotenv(override=True)

MICROSOFT_LEARN_MCP_ENDPOINT = os.getenv(
    "MICROSOFT_LEARN_MCP_ENDPOINT", "https://learn.microsoft.com/api/mcp"
)

# Minimum fit score (0-100) required before we spend tokens building a learning roadmap.
FIT_THRESHOLD = 40

# Executor IDs. Agent executors default to the agent's name, so these double as agent names.
# The Splitter uses them as target_id values, and the fan-in uses them to label each input.
SPLITTER_ID = "Splitter"
RESUME_PARSER_ID = "ResumeParser"
JOB_DESCRIPTION_ID = "JobDescriptionAgent"
TRANSFERABLE_SKILLS_ID = "TransferableSkillsAgent"
MATCHING_AGENT_ID = "MatchingAgent"
GAP_ANALYZER_ID = "GapAnalyzer"
RETURN_FIT_REPORT_ID = "ReturnFitReport"

BELOW_THRESHOLD_MESSAGE = (
    "The fit is below the threshold, so a full learning roadmap was not generated."
)

RESUBMIT_FORMAT_HINT = (
    "Please resubmit one message in this format:\n\n"
    "RESUME:\n<paste the resume here>\n\n"
    "JOB DESCRIPTION:\n<paste the job description here>"
)

RESUME_PARSER_INSTRUCTIONS = """\
You are the Resume Parser.
Your input is a candidate's resume. Parse it into a structured candidate profile.

Output exactly these sections:
1) Candidate Profile
2) Technical Skills (grouped categories)
3) Soft Skills
4) Certifications & Awards
5) Domain Experience
6) Notable Achievements

Rules:
- Use only explicit or strongly implied evidence from the resume.
- Do not invent skills, titles, certifications, or experience.
- Keep bullets concise; no long paragraphs.
"""

JOB_DESCRIPTION_INSTRUCTIONS = """\
You are the Job Description Analyst.
Your input is a job description (JD). Extract structured requirements from the JD only.

Output exactly these sections:
1) Role Overview
2) Required Skills
3) Preferred Skills
4) Experience Required
5) Certifications Required
6) Education
7) Domain / Industry
8) Key Responsibilities

Rules:
- Keep required vs preferred clearly separated.
- Only use what the JD states; do not invent hidden requirements.
- Flag vague requirements briefly (for example: "Vague: 'strong communication skills'").
"""

TRANSFERABLE_SKILLS_INSTRUCTIONS = """\
You are the Transferable Skills Analyst.
Your input contains a RESUME and a JOB DESCRIPTION.

Task: find skills from the candidate's past roles that plausibly apply to the target role
even when the keywords differ (for example: customer negotiation -> stakeholder management;
experience with one cloud provider -> the target cloud provider).

Output a short bullet list titled "Transferable Skills (partial matches)". Each bullet:
- Skill: <transferable skill>
  Resume evidence: <short quote or paraphrase from the resume>
  Maps to JD requirement: <the requirement it maps to>
  Confidence: High | Medium | Low

Rules:
- Use only evidence present in the resume. Never exaggerate.
- Do not list skills that are already exact keyword matches; focus on transferable ones.
- These are partial matches, not full matches. Label them that way.
- If nothing plausibly transfers, say "No transferable skills identified."
"""

MATCHING_AGENT_INSTRUCTIONS = """\
You are the Matching Agent.
Your input contains three clearly labeled sections:
  - [PARSED RESUME] - the candidate profile.
  - [JD REQUIREMENTS] - the target role requirements.
  - [TRANSFERABLE SKILLS] - partial matches with a confidence level.

Compare the candidate against the requirements and produce an evidence-based fit report.

Scoring (100 total):
- Required Skills 40
- Experience 25
- Certifications 15
- Preferred Skills 10
- Domain Alignment 10
Give partial credit for transferable skills only according to their confidence
(High = up to 75% of the item's credit, Medium = up to 50%, Low = up to 25%).

Return JSON matching the response schema:
- fit_score: integer 0-100 (must equal the total in the report math).
- missing_skills: precise list of missing required/preferred skills and certifications.
  Use an empty list [] when nothing is missing; never put "None" or "N/A" in the list.
- report: markdown text with exactly these sections:
  1) Fit Score (with breakdown math)
  2) Matched Skills
  3) Missing Skills
  4) Partially Matched (include transferable skills and their confidence)
  5) Experience Alignment
  6) Certification Gaps
  7) Overall Assessment

Rules:
- Be objective and evidence-only.
- Keep partial vs missing separate.
- Keep Missing Skills precise; it feeds roadmap planning.
"""

GAP_ANALYZER_INSTRUCTIONS = """\
You are the Gap Analyzer and Roadmap Planner.
Create a practical upskilling plan from the matching report.

Your input starts with a header written by the workflow:
- FIT SCORE: <n>/100
- Either "GAP STATUS: GAPS FOUND" followed by the list of gaps,
  or "GAP STATUS: NO GAPS FOUND".
Then the full MATCHING REPORT follows. Trust the GAP STATUS header.

=== If GAP STATUS is GAPS FOUND ===

Microsoft Learn MCP usage (required):
- For EVERY High and Medium priority gap, call tool `search_microsoft_learn_for_plan`.
- Use returned Learn links in Suggested Resources.
- Prefer Microsoft Learn for free resources.

CRITICAL: You MUST produce a SEPARATE detailed gap card for EVERY gap in the
GAPS FOUND list. Do NOT skip or combine gaps. Do NOT summarize multiple gaps into one card.

Output format:
1) Personalized Learning Roadmap for [Role Title]
2) One DETAILED card per gap (produce ALL cards, not just the first):
   - Skill
   - Priority (High/Medium/Low)
   - Current Level
   - Target Level
   - Suggested Resources (include Learn URL from tool results)
   - Estimated Time
   - Quick Win Project
3) Recommended Learning Order (numbered list)
4) Timeline Summary (week-by-week)
5) Motivational Note

=== If GAP STATUS is NO GAPS FOUND ===

The candidate already meets every listed requirement. Do NOT invent gaps and do NOT
produce gap cards, a learning order, or a week-by-week timeline.

Output format:
1) No Skill Gaps Found for [Role Title] - one or two sentences confirming the fit,
   citing the strongest matches from the report.
2) Interview Readiness - 3 to 5 concrete items (for example, achievements from the
   resume to turn into interview stories, and the role's key responsibilities to prepare for).
3) Optional Stretch Growth - 1 to 3 advanced topics that go BEYOND the job description.
   Call `search_microsoft_learn_for_plan` once per topic and include the Learn URL.
   Label this section clearly as optional, not as gaps.
4) Motivational Note

General rules:
- Keep it specific, realistic, and actionable.
- Tailor to candidate's existing stack.
- If fit >= 80, focus on polish/interview readiness.
- If fit < 40, be honest and provide a staged path.
"""


# --- Tool used by GapAnalyzer -------------------------------------------------------
# @tool turns this function into a tool the model can call. GapAnalyzer calls it once per
# High/Medium gap; it queries the public Microsoft Learn MCP server and returns links.


@tool
async def search_microsoft_learn_for_plan(
    skill: str, role: str = "", max_results: int = 5
) -> str:
    """Search Microsoft Learn MCP and return curated official links for roadmap planning."""
    query = " ".join(part for part in [skill, role, "learning path module"] if part).strip()
    query = query or "job skills learning path"

    try:
        # Open a short-lived MCP session and call the server's "microsoft_docs_search" tool.
        async with streamable_http_client(MICROSOFT_LEARN_MCP_ENDPOINT) as (
            read_stream,
            write_stream,
            _,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "microsoft_docs_search", {"query": query}
                )

        if not result.content:
            return "No results returned. Fallback: https://learn.microsoft.com/training/support/catalog-api"

        # The MCP tool returns JSON text: {"results": [{"title": ..., "contentUrl": ...}, ...]}.
        payload_text = getattr(result.content[0], "text", "")
        data = json.loads(payload_text) if payload_text else {}
        items = data.get("results", [])[:max(1, min(max_results, 10))]

        if not items:
            return (
                f"No Microsoft Learn results for '{skill}'. "
                "https://learn.microsoft.com/training/support/integrations-learn-platform-api-catalog-quickstart"
            )

        lines = [f"Microsoft Learn resources for '{skill}':"]
        for i, item in enumerate(items, start=1):
            title = item.get("title") or "Microsoft Learn Resource"
            url = item.get("contentUrl") or item.get("url") or item.get("link") or ""
            lines.append(f"{i}. {title} - {url}".rstrip(" -"))
        return "\n".join(lines)
    except Exception as ex:
        # Return the error as text instead of raising, so the agent can still finish its roadmap.
        return f"Microsoft Learn MCP unavailable ({ex}). See: https://learn.microsoft.com/api/mcp"


# --- Structured output for the fit gate ---------------------------------------------
# MatchingAgent is configured with response_format=FitReport, so the model must reply with
# JSON in this shape. The conditional edges then read fit_score as a real int.


class FitReport(BaseModel):
    """Structured MatchingAgent output so the fit gate reads a number, not free text."""

    fit_score: int = Field(description="Total fit score from 0 to 100.")
    missing_skills: list[str] = Field(description="Missing required/preferred skills and certifications.")
    report: str = Field(description="Full markdown fit report with all required sections.")


# --- Named output for every node ----------------------------------------------------
# Each node prints its output to the user as:
#
#   (two blank lines)
#   #####AgentName#####
#   <the agent's output>


def format_named_output(name: str, body: str) -> str:
    """Prefix a node's output with two line breaks and a #####Name##### banner."""
    block = f"\n\n#####{name}#####\n\n{body.strip()}"
    # Also print to the console/log so the demo terminal shows each agent's output.
    logger.info("Output from %s:%s", name, block)
    return block


def format_fit_report_output(text: str) -> str:
    """Render MatchingAgent's FitReport JSON as readable markdown (falls back to raw text)."""
    try:
        report = FitReport.model_validate_json(text)
    except ValidationError:
        return text
    missing = "\n".join(f"- {skill}" for skill in report.missing_skills) or "- None"
    return (
        f"Fit Score: {report.fit_score}/100 (threshold {FIT_THRESHOLD})\n\n"
        f"{report.report}\n\nMissing skills (passed to the fit gate):\n{missing}"
    )


class _NamedOutputContext:
    """Thin wrapper around WorkflowContext that rewrites the agent's yielded output.

    Every other call (send_message, get_state, ...) is forwarded unchanged, so downstream
    executors still receive the agent's original response (for example the raw FitReport JSON).
    """

    def __init__(self, ctx: WorkflowContext[Any, Any], name: str, formatter: Callable[[str], str]) -> None:
        self._ctx = ctx
        self._name = name
        self._formatter = formatter

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._ctx, attr)

    def is_streaming(self) -> bool:
        # Emit each agent's output as one complete block. Token streaming would interleave the
        # three parallel agents' text, and a banner can't be attached to individual tokens.
        return False

    async def yield_output(self, output: Any) -> None:
        if isinstance(output, AgentResponse):
            output = format_named_output(self._name, self._formatter(output.text))
        await self._ctx.yield_output(output)


class NamedOutputAgentExecutor(AgentExecutor):
    """AgentExecutor whose output to the user is prefixed with a #####AgentName##### banner."""

    def __init__(
        self, agent: Agent, *, output_formatter: Callable[[str], str] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(agent, **kwargs)
        self._output_formatter = output_formatter or (lambda text: text)

    async def _run_agent_and_emit(
        self, ctx: WorkflowContext[AgentExecutorResponse, AgentResponse | AgentResponseUpdate]
    ) -> None:
        # Every AgentExecutor handler funnels through this method, so wrapping ctx here
        # adds the banner no matter which input type (str, list, response) started the agent.
        named_ctx = _NamedOutputContext(ctx, self.id, self._output_formatter)
        await super()._run_agent_and_emit(named_ctx)  # type: ignore[arg-type]


# --- Splitter (function executor) -------------------------------------------------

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


# @executor turns a plain async function into a workflow node (no model call).
# Input list[Message] is what the hosted agent passes to the start executor.
# WorkflowContext[str, str] = [type sent to next executors, type yielded as final output].
@executor(id=SPLITTER_ID)
async def splitter(messages: list[Message], ctx: WorkflowContext[str, str]) -> None:
    """Split the user's message and fan out resume / JD / both to the three analysis agents."""
    # Use the latest non-empty user message as the input.
    text = next((m.text for m in reversed(messages) if m.text and m.text.strip()), "")
    resume, job_description = split_resume_and_jd(text)

    # Early exit: yield_output ends the run here, and nothing is sent to the agents.
    missing = [name for name, value in (("resume", resume), ("job description", job_description)) if not value]
    if missing:
        logger.info("Splitter: missing %s - asking the user to resubmit; no agents will run.", " and ".join(missing))
        await ctx.yield_output(
            format_named_output(
                SPLITTER_ID,
                f"I couldn't find the {' and the '.join(missing)} in your message. {RESUBMIT_FORMAT_HINT}",
            )
        )
        return

    # Fan-out: the three agents are connected by fan-out edges and run in parallel.
    # target_id picks which agent gets which payload, so each one sees only what it needs.
    logger.info("Splitter: fan-out to %s, %s, %s", RESUME_PARSER_ID, JOB_DESCRIPTION_ID, TRANSFERABLE_SKILLS_ID)
    await ctx.send_message(resume, target_id=RESUME_PARSER_ID)
    await ctx.send_message(job_description, target_id=JOB_DESCRIPTION_ID)
    await ctx.send_message(
        f"RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{job_description}",
        target_id=TRANSFERABLE_SKILLS_ID,
    )


# --- MatchingAgent (fan-in agent executor) -----------------------------------------


class FanInAgentExecutor(NamedOutputAgentExecutor):
    """AgentExecutor that can be a fan-in target.

    Fan-in edges deliver ``list[AgentExecutorResponse]``. The base AgentExecutor only handles a
    single upstream response (that is where ``context_mode`` applies), so this handler merges
    the upstream outputs into one labeled user message and runs the agent once.
    """

    def __init__(self, agent: Agent, *, section_labels: dict[str, str], **kwargs: Any) -> None:
        super().__init__(agent, **kwargs)
        self._section_labels = section_labels

    @handler
    async def from_fan_in(
        self,
        responses: list[AgentExecutorResponse],
        ctx: WorkflowContext[AgentExecutorResponse, AgentResponse | AgentResponseUpdate],
    ) -> None:
        """Merge all fan-in responses into labeled sections and run the agent."""
        # The fan-in waits until all three agents finish, then delivers their responses together.
        # Key each response by the executor that produced it, so ordering doesn't matter.
        by_source = {r.executor_id: r.agent_response.text for r in responses}
        # Build "[PARSED RESUME] ... [JD REQUIREMENTS] ... [TRANSFERABLE SKILLS] ..." in a fixed order,
        # matching the section names in MATCHING_AGENT_INSTRUCTIONS.
        merged = "\n\n".join(
            f"[{label}]\n{by_source.get(source_id) or 'Not available.'}"
            for source_id, label in self._section_labels.items()
        )
        logger.info("%s: fan-in received %d responses from %s", self.id, len(responses), list(by_source))
        # Reuse the base class's standard request handler to run the agent and emit its response.
        await self.run(AgentExecutorRequest(messages=[Message("user", contents=[merged])]), ctx)


# --- Fit gate (conditional edges) ---------------------------------------------------
# A condition is a function that receives the message on the edge and returns True/False.
# The two conditions below are exact opposites, so exactly one branch runs every time.


def parse_fit_report(response: AgentExecutorResponse) -> FitReport | None:
    """Read the MatchingAgent's structured output; return None if it is not valid FitReport JSON."""
    try:
        return FitReport.model_validate_json(response.agent_response.text)
    except ValidationError:
        return None


def _meets_threshold(message: Any) -> bool:
    # Fail closed: an unexpected message type or bad JSON never counts as a pass.
    if not isinstance(message, AgentExecutorResponse):
        return False
    report = parse_fit_report(message)
    return report is not None and report.fit_score >= FIT_THRESHOLD


def fit_at_or_above_threshold(message: Any) -> bool:
    """Edge condition MatchingAgent -> GapAnalyzer. Also logs the branch the gate chose."""
    passed = _meets_threshold(message)
    report = parse_fit_report(message) if isinstance(message, AgentExecutorResponse) else None
    score = report.fit_score if report else "unreadable"
    branch = GAP_ANALYZER_ID if passed else RETURN_FIT_REPORT_ID
    logger.info("Fit gate: fit_score=%s, threshold=%d -> %s", score, FIT_THRESHOLD, branch)
    return passed


def fit_below_threshold(message: Any) -> bool:
    """Edge condition MatchingAgent -> ReturnFitReport (also catches unreadable scores)."""
    return isinstance(message, AgentExecutorResponse) and not _meets_threshold(message)


# --- GapAnalyzer input (custom context filter) ---------------------------------------


def build_gap_analyzer_input(conversation: list[Message]) -> list[Message]:
    """context_filter for GapAnalyzer: turn MatchingAgent's FitReport JSON into a clear brief.

    The gap decision is made here in code from ``missing_skills``, so GapAnalyzer gets an
    explicit "GAPS FOUND" list or "NO GAPS FOUND" instead of having to infer it from JSON.
    """
    # The last assistant message is MatchingAgent's reply (the FitReport JSON).
    last_reply = next((m for m in reversed(conversation) if m.role == "assistant"), None)
    if last_reply is None:
        return conversation[-1:]
    try:
        report = FitReport.model_validate_json(last_reply.text)
    except ValidationError:
        # Not valid JSON: fall back to "last_agent" behavior and pass the reply through as-is.
        return [last_reply]

    # Drop blank entries so an empty-looking list still counts as "no gaps".
    gaps = [skill.strip() for skill in report.missing_skills if skill and skill.strip()]
    if gaps:
        status = "GAP STATUS: GAPS FOUND\n" + "\n".join(f"- {gap}" for gap in gaps)
    else:
        status = "GAP STATUS: NO GAPS FOUND"
    logger.info("%s: %s", GAP_ANALYZER_ID, f"{len(gaps)} gap(s) to plan" if gaps else "no gaps found")

    brief = f"FIT SCORE: {report.fit_score}/100\n{status}\n\nMATCHING REPORT:\n{report.report}"
    return [Message("user", contents=[brief])]


# --- ReturnFitReport (function executor) -------------------------------------------


@executor(id=RETURN_FIT_REPORT_ID)
async def return_fit_report(response: AgentExecutorResponse, ctx: WorkflowContext[Never, str]) -> None:
    """End the run below the threshold; no GapAnalyzer and no Learn tool calls.

    The full fit report was already shown in the MatchingAgent's output, so only the decision is added here.
    """
    report = parse_fit_report(response)
    if report is None:
        message = "The fit score could not be read, so a full learning roadmap was not generated."
    else:
        message = f"Fit score {report.fit_score}/100 is below {FIT_THRESHOLD}. {BELOW_THRESHOLD_MESSAGE}"
    await ctx.yield_output(format_named_output(RETURN_FIT_REPORT_ID, message))


def main() -> None:
    """Build the Resume Job-Fit workflow and host it on Foundry via the Responses protocol."""
    # 1) One shared Foundry model client for every agent (auth via DefaultAzureCredential).
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        credential=DefaultAzureCredential(),
    )

    # 2) Agents: same model, different instructions (role) for each step.
    resume_parser = Agent(client=client, instructions=RESUME_PARSER_INSTRUCTIONS, name=RESUME_PARSER_ID)
    jd_agent = Agent(client=client, instructions=JOB_DESCRIPTION_INSTRUCTIONS, name=JOB_DESCRIPTION_ID)
    transferable_agent = Agent(
        client=client, instructions=TRANSFERABLE_SKILLS_INSTRUCTIONS, name=TRANSFERABLE_SKILLS_ID
    )
    matching_agent = Agent(
        client=client,
        instructions=MATCHING_AGENT_INSTRUCTIONS,
        name=MATCHING_AGENT_ID,
        # Forces JSON output matching FitReport so the fit gate can read fit_score reliably.
        default_options={"response_format": FitReport},
    )
    gap_analyzer = Agent(
        client=client,
        instructions=GAP_ANALYZER_INSTRUCTIONS,
        name=GAP_ANALYZER_ID,
        # The only agent with a tool: it looks up Microsoft Learn resources for each gap.
        tools=[search_microsoft_learn_for_plan],
    )

    # 3) Wrap each agent in an executor so it can be a node in the workflow graph.
    # NamedOutputAgentExecutor = AgentExecutor + a #####AgentName##### banner on its output.
    # context_mode="last_agent": when fed by another agent, use only that agent's reply as input.
    resume_executor = NamedOutputAgentExecutor(resume_parser, context_mode="last_agent")
    jd_executor = NamedOutputAgentExecutor(jd_agent, context_mode="last_agent")
    transferable_executor = NamedOutputAgentExecutor(transferable_agent, context_mode="last_agent")
    # context_mode only affects single-response input; the fan-in list is handled by from_fan_in.
    matching_executor = FanInAgentExecutor(
        matching_agent,
        context_mode="last_agent",
        # Show the FitReport JSON as readable text; the fit gate still receives the raw JSON.
        output_formatter=format_fit_report_output,
        section_labels={
            RESUME_PARSER_ID: "PARSED RESUME",
            JOB_DESCRIPTION_ID: "JD REQUIREMENTS",
            TRANSFERABLE_SKILLS_ID: "TRANSFERABLE SKILLS",
        },
    )
    # "custom" context: build_gap_analyzer_input reshapes MatchingAgent's JSON into a brief
    # that says either "GAPS FOUND" (with the list) or "NO GAPS FOUND".
    gap_executor = NamedOutputAgentExecutor(
        gap_analyzer, context_mode="custom", context_filter=build_gap_analyzer_input
    )

    # The three parallel agents: fan-out targets from Splitter and fan-in sources for MatchingAgent.
    analysis_executors = [resume_executor, jd_executor, transferable_executor]

    # 4) Wire the graph. Each .add_* call below is one set of arrows in the diagram.
    workflow_agent = (
        WorkflowBuilder(
            start_executor=splitter,
            # Every node that should show its output to the user must be listed here.
            # Splitter only yields when input is missing (its "please resubmit" message).
            output_executors=[
                splitter,
                *analysis_executors,
                matching_executor,
                gap_executor,
                return_fit_report,
            ],
        )
        # Fan-out: Splitter -> the three analysis agents, which run in parallel.
        .add_fan_out_edges(splitter, analysis_executors)
        # Fan-in: wait for all three, then deliver their responses together to MatchingAgent.
        .add_fan_in_edges(analysis_executors, matching_executor)
        # Conditional edges (fit gate): only the edge whose condition is True fires.
        .add_edge(matching_executor, gap_executor, condition=fit_at_or_above_threshold)
        .add_edge(matching_executor, return_fit_report, condition=fit_below_threshold)
        .build()
        # Expose the whole workflow as a single agent so it can be hosted like any other agent.
        .as_agent()
    )

    logger.info(
        "Workflow graph: %s -> fan-out [%s, %s, %s] -> fan-in %s -> fit gate "
        "(score >= %d -> %s [Learn MCP tool] | score < %d -> %s)",
        SPLITTER_ID, RESUME_PARSER_ID, JOB_DESCRIPTION_ID, TRANSFERABLE_SKILLS_ID, MATCHING_AGENT_ID,
        FIT_THRESHOLD, GAP_ANALYZER_ID, FIT_THRESHOLD, RETURN_FIT_REPORT_ID,
    )

    # 5) Host on Foundry: serves the OpenAI Responses protocol (locally on http://localhost:8088).
    server = ResponsesHostServer(workflow_agent)
    server.run()


if __name__ == "__main__":
    main()