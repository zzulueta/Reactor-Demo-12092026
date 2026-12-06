"""CandidateSupportDesk: all-to-all handoffs between five support agents.

Run the Responses host by default, or run `python main.py --cli` for a terminal.
Set FOUNDRY_PROJECT_ENDPOINT and AZURE_AI_MODEL_DEPLOYMENT_NAME and sign in to
Azure before running. The demo has no application database or calendar tools.
Each specialist owns the conversation until it hands off; Exit, Goodbye, or Done ends it.
In the terminal, FrontDoor greets before input. In the hosted interface, send an
initial message to receive the greeting, then reply with an option or request.
"""

import argparse
import asyncio
import logging
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Mapping, Sequence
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
    WorkflowRunState,
)
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import (
    HandoffAgentExecutor,
    HandoffAgentUserRequest,
    HandoffConfiguration,
    TerminationCondition,
)
from agent_framework_foundry_hosting import ResponsesHostServer
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

logger = logging.getLogger("candidate-support-desk")
WORKFLOW_NAME = "CandidateSupportDesk"
FRONT_DOOR = "FrontDoor"
SPECIALISTS = ("Status", "Scheduling", "Coaching", "Feedback")
EXIT_COMMANDS = frozenset({"exit", "goodbye", "done"})
MENU_REQUEST = re.compile(r"\b(menu|start over)\b", re.IGNORECASE)
GREETING_WORDS = frozenset({
    "hi", "hello", "hey", "hiya", "howdy", "greetings", "yo", "good", "morning",
    "afternoon", "evening", "day", "there", "help", "please", "start", "thanks",
})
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


SHARED_INSTRUCTIONS = """\
You are part of CandidateSupportDesk and share the conversation with all agents.
Do not print your name or a title banner; the workflow adds it automatically.
"""

ROUTES = {
    "Status": "application stage and application progress (option 1)",
    "Scheduling": "booking or moving interviews (option 2)",
    "Coaching": "career advice, skill gaps, interview preparation, and learning paths (option 3)",
    "Feedback": "interpreting a hiring outcome and next steps (option 4)",
}


def routing_list(exclude: str | None = None) -> str:
    return "\n".join(
        f"- handoff_to_{name}: {topic}." for name, topic in ROUTES.items() if name != exclude
    )


def specialist_instructions(name: str) -> str:
    return f"""\
You are the {name} specialist. Requests about {ROUTES[name]} are yours: answer them
yourself. The user's latest message was routed to you, so do not send it back.
Keep answers concise. Ask for missing details rather than inventing facts.
This is a demonstration with no application database or calendar integration.
Never claim to have looked up a record, booked/moved an interview, or retrieved
private hiring feedback. Use user-provided information and explain limitations.

Keep control for follow-up questions within your specialty. Only when the user's
latest message clearly changes to another specialist's topic, transfer it
immediately using the matching handoff tool:
{routing_list(exclude=name)}
- handoff_to_FrontDoor: only when the user's latest message asks for the main
  menu or to start over.
Call the tool, rather than merely saying you will transfer the conversation.
Do not require answers to your previous questions before transferring a new topic.
If the topic is unclear, ask the user a clarifying question yourself.
Do not hand back merely to summarize or close a resolved request.
"""

ROLES = {
    FRONT_DOOR: (
        "Shows the main menu and routes the user to the right specialist.",
        f"""\
You are a router only. Never answer the user's request yourself; always call
exactly one handoff tool for the user's latest request:
{routing_list()}
If the request is ambiguous or covers several topics, choose the closest
specialist; specialists clarify details and can transfer to each other.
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
    # Only the user ends the chat; an answered request keeps waiting for the next message.
    return bool(conversation) and conversation[-1].role == "user" and is_exit_command(conversation[-1].text)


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
            if not text.strip():
                return
            output = format_named_output(self._name, text)
        await self._ctx.yield_output(output)


class NamedHandoffAgentExecutor(HandoffAgentExecutor):
    def __init__(
        self,
        agent: Agent,
        handoffs: Sequence[HandoffConfiguration],
        *,
        is_start_agent: bool = False,
        termination_condition: TerminationCondition | None = None,
    ) -> None:
        super().__init__(
            agent, handoffs,
            is_start_agent=is_start_agent,
            termination_condition=termination_condition,
        )
        self._ensure_trailing_user_turn = True
        # Handoff tool results that must accompany the next model call (see _run_agent).
        self._pending_tool_results: list[Message] = []

    def _build_invocation_messages(self) -> list[Message]:
        return [*self._pending_tool_results, *super()._build_invocation_messages()]

    async def _run_agent(
        self, ctx: WorkflowContext[Any, Any], *, messages: list[Message] | None = None
    ) -> AgentResponse | None:
        if self.id == FRONT_DOOR and self._should_show_menu():
            # The base executor clears the cache after this run. Keep the result of an
            # earlier handoff call; the model rejects a function call without its output.
            self._pending_tool_results.extend(
                message for message in self._cache
                if any(content.type == "function_result" for content in message.contents)
            )
            # Deterministic menu: no model call, so FrontDoor's model turns always route.
            response = AgentResponse(messages=[
                Message(role="assistant", contents=[FRONT_DOOR_GREETING], author_name=FRONT_DOOR)
            ])
            await ctx.yield_output(response)
            return response
        # A specialist handed control again without a new user message was bounced back
        # by another agent; it must answer, so agents cannot hand off to each other forever.
        bounced = self.id in SPECIALISTS and not any(message.role == "user" for message in self._cache)
        options = self._agent.default_options
        previous_tool_choice = options.get("tool_choice")
        if bounced:
            logger.warning("%s was handed back without a new user message; answering directly.", self.id)
            options["tool_choice"] = "none"
        try:
            # HandoffAgentExecutor bypasses AgentExecutor's invocation-message helper.
            response = await super()._run_agent(
                ctx, messages=messages if messages is not None else self._build_invocation_messages()
            )
        finally:
            options["tool_choice"] = previous_tool_choice
        self._pending_tool_results.clear()
        if response is not None and not response.text.strip() and not any(
            content.type == "function_call"
            for message in response.messages for content in message.contents
        ):
            logger.error("Agent %s returned neither text nor a tool call.", self.id)
            raise RuntimeError(f"Agent {self.id} returned neither text nor a tool call.")
        return response

    def _should_show_menu(self) -> bool:
        """Show the menu for greetings and menu requests; route everything else."""
        latest_user = next(
            (message for message in reversed(self._full_conversation) if message.role == "user"), None
        )
        text = latest_user.text if latest_user is not None else ""
        words = re.findall(r"[a-z']+", text.casefold())
        return bool(MENU_REQUEST.search(text)) or all(word in GREETING_WORDS for word in words)

    async def on_checkpoint_save(self) -> dict[str, Any]:
        state = await super().on_checkpoint_save()
        state["pending_tool_results"] = [message.to_dict() for message in self._pending_tool_results]
        return state

    async def on_checkpoint_restore(self, state: dict[str, Any]) -> None:
        await super().on_checkpoint_restore(state)
        self._pending_tool_results = [
            Message.from_dict(message) for message in state.get("pending_tool_results", [])
        ]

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
            instructions=SHARED_INSTRUCTIONS + instructions
            + ("\n\n" + specialist_instructions(name) if name in SPECIALISTS else ""),
            require_per_service_call_history_persistence=True,
            # FrontDoor is a pure router: every model turn must select a specialist.
            default_options={"tool_choice": "required"} if name == FRONT_DOOR else None,
        )
        for name, (description, instructions) in ROLES.items()
    }
    participants = {
        name: NamedHandoffAgentExecutor(
            agent,
            handoffs=[
                HandoffConfiguration(target=agents[target], description=ROLES[target][0])
                for target in agents if target != name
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
    # All-to-all edges synchronize history and deliver the selected handoff.
    for name, participant in participants.items():
        builder.add_fan_out_edges(
            participant, [other for target, other in participants.items() if target != name]
        )
    return builder.build()


class CandidateSupportDeskAgent(WorkflowAgent):
    """Accept ordinary chat replies for the framework's pending handoff requests."""

    def __init__(
        self, workflow: Workflow, *, workflow_factory: Callable[[], Workflow] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(workflow, **kwargs)
        self._workflow_factory = workflow_factory
        self._workflow_has_run = False

    def reset_workflow(self) -> None:
        if self._workflow_factory is None:
            raise RuntimeError("reset_workflow requires a workflow_factory")
        self._workflow = self._workflow_factory()
        self._workflow_has_run = False

    async def _run_core(
        self,
        input_messages: Sequence[Message],
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterable[WorkflowEvent]:
        # A restored or finished conversation without a pending request has ended (Exit).
        # Its agents would ignore new input, so start a new conversation with clean state.
        if (
            input_messages
            and self._workflow_has_run
            and self._workflow_factory is not None
            and self._workflow.status != WorkflowRunState.IDLE_WITH_PENDING_REQUESTS
        ):
            logger.info("Previous conversation ended; starting a new one.")
            self.reset_workflow()
        self._workflow_has_run = True
        async for event in super()._run_core(input_messages, *args, **kwargs):
            yield event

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
        super().__init__(CandidateSupportDeskAgent(
            build_workflow(client), workflow_factory=lambda: build_workflow(client), name=WORKFLOW_NAME
        ))

    async def _handle_inner_workflow(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        # WorkflowAgent holds mutable workflow state, so concurrent requests must
        # not replace it while another request is restoring or running.
        async with self._workflow_lock:
            if not isinstance(self._agent, CandidateSupportDeskAgent):
                raise TypeError("CandidateSupportDeskServer requires a CandidateSupportDeskAgent")
            self._agent.reset_workflow()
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