"""CandidateSupportDesk: FrontDoor <-> Status/Scheduling/Coaching/Feedback.

Run the Responses host by default, or run `python main.py --cli` for a terminal.
Set FOUNDRY_PROJECT_ENDPOINT and AZURE_AI_MODEL_DEPLOYMENT_NAME and sign in to
Azure before running. The demo has no application database or calendar tools.
Each specialist owns the conversation until it hands back or resolves the request.
In the terminal, FrontDoor greets before input. In the hosted interface, send an
initial message to receive the greeting, then reply with an option or request.
"""

import argparse
import asyncio
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterable, Mapping, Sequence
from typing import Any

from agent_framework import (
    Agent,
    AgentResponse,
    AgentResponseUpdate,
    Message,
    Workflow,
    WorkflowAgent,
    WorkflowBuilder,
    WorkflowContext,
    WorkflowEvent,
)
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import (
    HandoffAgentExecutor,
    HandoffAgentUserRequest,
    HandoffConfiguration,
)
from agent_framework_foundry_hosting import ResponsesHostServer
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

logger = logging.getLogger("candidate-support-desk")
WORKFLOW_NAME = "CandidateSupportDesk"
FRONT_DOOR = "FrontDoor"
SPECIALISTS = ("Status", "Scheduling", "Coaching", "Feedback")
EXIT_COMMANDS = frozenset({"exit", "goodbye", "done"})
RESOLVED_MARKER = "[REQUEST_RESOLVED]"
GOODBYE = "Goodbye! Candidate Support Desk is now closed."
FRONT_DOOR_GREETING = """\
Hi! Welcome to Candidate Support Desk. I can help with:
1. Status - understand your application stage.
2. Scheduling - prepare an interview booking or rescheduling request.
3. Coaching - identify skill gaps and plan your learning.
4. Feedback - understand hiring feedback and next steps.

What would you like help with? Choose 1-4 or describe your request.
Type Exit, Goodbye, or Done to end the conversation.
"""


def format_named_output(name: str, body: str) -> str:
    block = f"\n\n#####{name}#####\n\n{body.strip()}"
    logger.info("Output from %s:%s", name, block)
    return block


COMMON_INSTRUCTIONS = """\
You are part of CandidateSupportDesk and share the conversation with all agents.
Do not print your name or a title banner; the workflow adds it automatically.
Keep answers concise. Ask for missing details rather than inventing facts.
This is a demonstration with no application database or calendar integration.
Never claim to have looked up a record, booked/moved an interview, or retrieved
private hiring feedback. Use user-provided information and explain limitations.
"""

SPECIALIST_INSTRUCTIONS = f"""\
Keep control for follow-up questions within your specialty. For a new topic outside
your specialty, call the handoff tool to FrontDoor, which routes the new topic.
Do not hand back merely to summarize or close a resolved request.
When you have fully answered the request with available information and no more
clarification is needed, end your answer with {RESOLVED_MARKER} on its own line.
Do not use that marker while asking a question or requesting a handoff.
"""

ROLES = {
    FRONT_DOOR: (
        "Starts the chat and hands off to the right candidate-support specialist.",
        f"""\
On your FIRST turn, greet the person and show this menu:
{FRONT_DOOR_GREETING}
Do not hand off on that first turn. Wait for the person to choose an option or
describe their request. Do not repeat the greeting on later turns or on handback.

On subsequent turns, clarify ambiguous requests and hand off using the available tools:
- Status: application stage and application progress.
- Scheduling: booking or moving interviews.
- Coaching: skill gaps, interview preparation, and learning paths.
- Feedback: interpreting a hiring outcome and next steps.
Map choices 1, 2, 3, and 4 to Status, Scheduling, Coaching, and Feedback respectively.
Use the appropriate handoff tool as soon as the topic is clear. You are not a
central manager: do not supervise specialist turns or answer their tasks yourself.
If a specialist hands back for a new topic, route it using the shared history.
If there are multiple topics, start with the user's priority, or ask which is first.
""",
    ),
    "Status": (
        "Explains the application stage and progress from supplied application information.",
        "Help the candidate understand their application stage. Ask for the application "
        "reference and the latest status notification if needed. Explain the stage, "
        "what remains unknown, and how to obtain an authoritative update.",
    ),
    "Scheduling": (
        "Helps arrange or move interviews, including availability and time zones.",
        "Help book or move an interview. Collect the application reference, current "
        "appointment if rescheduling, preferred slots, and time zone. Prepare a concise "
        "scheduling request for the recruiter; explain that no calendar booking was made.",
    ),
    "Coaching": (
        "Identifies skill gaps and suggests interview preparation and learning paths.",
        "Use the supplied resume, job requirements, or stated goals to identify skill "
        "gaps and suggest a prioritized learning path with concrete practice tasks. "
        "Ask for the target role and relevant background when they are missing.",
    ),
    "Feedback": (
        "Explains supplied hiring feedback, the outcome, and constructive next steps.",
        "Ask for the outcome notification or feedback if missing. Explain only what "
        "that evidence supports and give constructive next steps. Do not invent "
        "rejection reasons or promise hiring outcomes.",
    ),
}


def is_exit_command(text: str) -> bool:
    return text.strip().casefold() in EXIT_COMMANDS


def should_terminate(conversation: list[Message]) -> bool:
    if not conversation:
        return False
    latest = conversation[-1]
    if latest.role == "user":
        return is_exit_command(latest.text)
    return (
        latest.role == "assistant"
        and latest.author_name in SPECIALISTS
        and latest.text.rstrip().endswith(RESOLVED_MARKER)
    )


class _NamedOutputContext:
    """Display full named blocks while keeping the framework's broadcast unchanged."""

    def __init__(self, ctx: WorkflowContext[Any, Any], name: str) -> None:
        self._ctx = ctx
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._ctx, attr)

    def is_streaming(self) -> bool:
        return False

    async def yield_output(self, output: Any) -> None:
        if isinstance(output, AgentResponse):
            text = output.text.rstrip()
            if self._name in SPECIALISTS and text.endswith(RESOLVED_MARKER):
                text = text.removesuffix(RESOLVED_MARKER).rstrip()
            if not text.strip():
                return
            output = format_named_output(self._name, text)
        await self._ctx.yield_output(output)


class NamedHandoffAgentExecutor(HandoffAgentExecutor):
    async def _run_agent_and_emit(self, ctx: WorkflowContext[Any, Any]) -> None:
        if self._cache and self._cache[-1].role == "user" and is_exit_command(self._cache[-1].text):
            await ctx.yield_output(format_named_output(WORKFLOW_NAME, GOODBYE))
            self._cache.clear()
            return
        await super()._run_agent_and_emit(_NamedOutputContext(ctx, self.id))  # type: ignore[arg-type]


def build_workflow(client: FoundryChatClient) -> Workflow:
    agents = {
        name: Agent(
            client=client,
            name=name,
            description=description,
            instructions=COMMON_INSTRUCTIONS + instructions
            + ("\n\n" + SPECIALIST_INSTRUCTIONS if name in SPECIALISTS else ""),
            require_per_service_call_history_persistence=True,
        )
        for name, (description, instructions) in ROLES.items()
    }
    participants = {
        name: NamedHandoffAgentExecutor(
            agent,
            handoffs=[
                HandoffConfiguration(target=agents[target], description=ROLES[target][0])
                for target in (SPECIALISTS if name == FRONT_DOOR else (FRONT_DOOR,))
            ],
            is_start_agent=name == FRONT_DOOR,
            termination_condition=should_terminate,
        )
        for name, agent in agents.items()
    }
    builder = WorkflowBuilder(
        name=WORKFLOW_NAME,
        start_executor=participants[FRONT_DOOR],
        output_from=list(participants.values()),
    )
    # All-to-all edges synchronize history; handoff tools restrict actual control.
    for name, participant in participants.items():
        builder.add_fan_out_edges(
            participant, [other for target, other in participants.items() if target != name]
        )
    return builder.build()


class CandidateSupportDeskAgent(WorkflowAgent):
    """Accept ordinary chat replies for the framework's pending handoff requests."""

    def _extract_function_responses(
        self,
        input_messages: Sequence[Message],
        pending_requests: Mapping[str, WorkflowEvent[Any]] | None = None,
    ) -> dict[str, Any]:
        handoff_requests = {
            request_id: request
            for request_id, request in (pending_requests or {}).items()
            if isinstance(request.data, HandoffAgentUserRequest)
        }
        if not handoff_requests:
            return super()._extract_function_responses(input_messages, pending_requests)

        # The base parser accepts only protocol replies, not ordinary chat text.
        protocol_messages: list[Message] = []
        for message in input_messages:
            contents = [
                content for content in message.contents
                if content.type in {"function_result", "function_approval_response", "computer_tool_result"}
            ]
            if contents:
                protocol_messages.append(Message(role=message.role, contents=contents))
        responses = super()._extract_function_responses(protocol_messages, pending_requests)
        latest_user = next(
            (
                message for message in reversed(input_messages)
                if message.role == "user" and any(content.type == "text" for content in message.contents)
            ),
            None,
        )
        if latest_user is not None:
            if not latest_user.text.strip():
                raise ValueError("Please enter a message before continuing.")
            for request_id in handoff_requests:
                if request_id not in responses:
                    responses[request_id] = HandoffAgentUserRequest.create_response(latest_user)
        if not responses:
            raise ValueError("Please reply with an option or describe your request.")
        return responses

    def _convert_workflow_event_to_agent_response_updates(
        self, response_id: str, event: WorkflowEvent[Any], role_gate: Any
    ) -> list[AgentResponseUpdate]:
        # A normal chat message resumes the request; do not expose a function call.
        if event.type == "request_info" and isinstance(event.data, HandoffAgentUserRequest):
            return []
        return super()._convert_workflow_event_to_agent_response_updates(response_id, event, role_gate)


class CandidateSupportDeskServer(ResponsesHostServer):
    """Rebuild the stateful workflow per request; the host restores its checkpoint."""

    def __init__(self, client: FoundryChatClient) -> None:
        self._client = client
        self._workflow_lock = asyncio.Lock()
        super().__init__(CandidateSupportDeskAgent(build_workflow(client), name=WORKFLOW_NAME))

    async def _handle_inner_workflow(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        # WorkflowAgent holds mutable workflow state, so concurrent requests must
        # not replace it while another request is restoring or running.
        async with self._workflow_lock:
            if not isinstance(self._agent, CandidateSupportDeskAgent):
                raise TypeError("CandidateSupportDeskServer requires a CandidateSupportDeskAgent")
            self._agent._workflow = build_workflow(self._client)
            async for event in super()._handle_inner_workflow(*args, **kwargs):
                yield event


async def display_events(stream: AsyncIterable[WorkflowEvent]) -> list[WorkflowEvent]:
    pending = []
    async for event in stream:
        if event.type == "output" and isinstance(event.data, str):
            print(event.data, flush=True)
        elif event.type == "request_info":
            if not isinstance(event.data, HandoffAgentUserRequest):
                raise TypeError(f"Unsupported input request from {event.executor_id}: {type(event.data).__name__}")
            pending.append(event)
    return pending


def read_message() -> str:
    while True:
        message = input("You: ")
        if message.strip():
            return message
        print("Please enter a message.")


async def run_cli(client: FoundryChatClient) -> None:
    workflow = build_workflow(client)
    pending = await display_events(
        workflow.run("Start the conversation with your greeting and options.", stream=True)
    )
    while pending:
        text = read_message()
        exiting = is_exit_command(text)
        responses = {
            request.request_id: (
                HandoffAgentUserRequest.terminate() if exiting
                else HandoffAgentUserRequest.create_response(text)
            )
            for request in pending
        }
        pending = await display_events(workflow.run(responses=responses, stream=True))
        if exiting:
            print(format_named_output(WORKFLOW_NAME, GOODBYE))
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", action="store_true", help="Chat in the terminal instead of serving HTTP.")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    load_dotenv(override=True)
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        credential=DefaultAzureCredential(),
    )
    if args.cli:
        asyncio.run(run_cli(client))
    else:
        CandidateSupportDeskServer(client).run(port=args.port)


if __name__ == "__main__":
    main()