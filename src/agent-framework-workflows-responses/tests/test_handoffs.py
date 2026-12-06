import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agent_framework import AgentResponse, ChatResponse, Content, InMemoryCheckpointStorage, Message
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import HandoffAgentExecutor
from azure.ai.projects.aio import AIProjectClient
from openai import AsyncOpenAI

from main import (
    CandidateSupportDeskAgent,
    FRONT_DOOR,
    ROLES,
    WORKFLOW_NAME,
    build_workflow,
)


def text_response(name: str, text: str) -> ChatResponse:
    return ChatResponse(messages=[Message(role="assistant", author_name=name, contents=[text])])


def handoff_response(source: str, target: str, *, with_text: bool = True) -> ChatResponse:
    return ChatResponse(messages=[
        Message(
            role="assistant",
            author_name=source,
            contents=[
                *([Content.from_text("Transferring your request.")] if with_text else []),
                Content.from_function_call(
                    call_id=f"{source}-{target}", name=f"handoff_to_{target}", arguments="{}"
                ),
            ],
        )
    ])


class HandoffTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self, agent: CandidateSupportDeskAgent, text: str) -> AgentResponse:
        updates = [update async for update in agent.run(text, stream=True)]
        return AgentResponse.from_updates(updates)

    def make_client(self, responses: list[ChatResponse]) -> FoundryChatClient:
        project_client = MagicMock(spec=AIProjectClient)
        project_client.get_openai_client.return_value = MagicMock(spec=AsyncOpenAI)
        client = FoundryChatClient(project_client=project_client, model="test-model")
        # Like the Responses API, each agent's earlier calls stay on the service; the
        # next request from that agent must supply outputs for its open function calls.
        open_calls: dict[str, set[str]] = {}
        self.open_calls = open_calls

        async def get_response(messages, *, options, **kwargs):
            response = responses.pop(0)
            tool_names = {tool.name for tool in options["tools"]}
            caller = next(name for name in ROLES if f"handoff_to_{name}" not in tool_names)
            for message in response.messages:
                for content in message.contents:
                    if content.type == "function_call":
                        self.assertIn(content.name, tool_names)
            self.assertIn(messages[-1].role, {"user", "tool"})
            results = {
                content.call_id for message in messages for content in message.contents
                if content.type == "function_result"
            }
            missing = open_calls.get(caller, set()) - results
            self.assertFalse(missing, f"No tool output found for function call {missing}")
            open_calls[caller] = {
                content.call_id for message in response.messages for content in message.contents
                if content.type == "function_call"
            }
            return response

        client._inner_get_response = AsyncMock(side_effect=get_response)
        return client

    async def test_every_agent_can_handoff_to_every_other_agent(self):
        for source in ROLES:
            for target in ROLES:
                if source == target:
                    continue
                with self.subTest(source=source, target=target):
                    responses = []
                    if source != FRONT_DOOR:
                        responses.extend([
                            handoff_response(FRONT_DOOR, source),
                            text_response(source, "Please provide more details."),
                        ])
                    responses.extend([
                        handoff_response(source, target),
                        text_response(target, "What would you like help with?"),
                    ])
                    client = self.make_client(responses)
                    workflow = build_workflow(client)
                    agent = CandidateSupportDeskAgent(workflow, name=WORKFLOW_NAME)
                    await self.run_turn(agent, "Hello")
                    if source != FRONT_DOOR:
                        await self.run_turn(agent, f"I need help from {source}")
                    result = await self.run_turn(agent, f"Change topic to {target}")
                    self.assertIn(f"#####{target}#####", result.text)
                    self.assertFalse(responses)
                    for executor in workflow.get_executors_list():
                        state = await executor.on_checkpoint_save()
                        self.assertNotIn(
                            "please continue.",
                            [message.text for message in state["full_conversation"]],
                        )

    async def test_topic_changes_while_specialists_are_waiting_for_details(self):
        responses = [
            handoff_response(FRONT_DOOR, "Status"),
            text_response("Status", "What is your application reference?"),
            handoff_response("Status", "Scheduling"),
            text_response("Scheduling", "What dates and time zone work for you?"),
            handoff_response("Scheduling", "Coaching", with_text=False),
            text_response("Coaching", "What is your target role?"),
        ]
        agent = CandidateSupportDeskAgent(build_workflow(self.make_client(responses)), name=WORKFLOW_NAME)
        await self.run_turn(agent, "Hello")
        await self.run_turn(agent, "What is my application status?")
        scheduling = await self.run_turn(agent, "I want to schedule an interview")
        coaching = await self.run_turn(agent, "I need career advice")
        self.assertIn("#####Scheduling#####", scheduling.text)
        self.assertIn("#####Coaching#####", coaching.text)
        self.assertFalse(responses)

    async def test_empty_response_is_an_explicit_error(self):
        client = self.make_client([])
        workflow = build_workflow(client)
        agent = CandidateSupportDeskAgent(workflow, name=WORKFLOW_NAME)
        await self.run_turn(agent, "Hello")
        with patch.object(
            HandoffAgentExecutor, "_run_agent",
            new=AsyncMock(return_value=AgentResponse(messages=[])),
        ), self.assertLogs("candidate-support-desk", level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "neither text nor a tool call"):
                await self.run_turn(agent, "What is my application status?")
        self.assertIn("FrontDoor", logs.output[0])

    async def test_menu_is_shown_without_model_and_on_request(self):
        responses = [
            handoff_response(FRONT_DOOR, "Status"),
            text_response("Status", "What is your application reference?"),
            handoff_response("Status", FRONT_DOOR),
        ]
        client = self.make_client(responses)
        agent = CandidateSupportDeskAgent(build_workflow(client), name=WORKFLOW_NAME)
        greeting = await self.run_turn(agent, "Hello")
        self.assertIn("#####FrontDoor#####", greeting.text)
        self.assertIn("Welcome to Candidate Support Desk", greeting.text)
        self.assertEqual(client._inner_get_response.call_count, 0)
        await self.run_turn(agent, "What is my application status?")
        menu = await self.run_turn(agent, "Show me the main menu")
        self.assertIn("Welcome to Candidate Support Desk", menu.text)
        self.assertFalse(responses)
        # Every FrontDoor model call must be forced to pick a handoff tool.
        front_door_calls = [
            call for call in client._inner_get_response.call_args_list
            if any(tool.name == "handoff_to_Status" for tool in call.kwargs["options"]["tools"])
            and not any(tool.name == "handoff_to_FrontDoor" for tool in call.kwargs["options"]["tools"])
        ]
        self.assertEqual(len(front_door_calls), 1)
        self.assertIn("required", str(front_door_calls[0].kwargs["options"]["tool_choice"]))

    async def test_first_message_with_a_request_routes_without_the_menu(self):
        responses = [
            handoff_response(FRONT_DOOR, "Feedback"),
            text_response("Feedback", "Please share the feedback you received."),
        ]
        agent = CandidateSupportDeskAgent(build_workflow(self.make_client(responses)), name=WORKFLOW_NAME)
        result = await self.run_turn(agent, "I want to provide feedback")
        self.assertIn("#####Feedback#####", result.text)
        self.assertNotIn("Welcome to Candidate Support Desk", result.text)
        self.assertFalse(responses)

    async def test_bounced_specialist_must_answer_instead_of_looping(self):
        responses = [
            handoff_response(FRONT_DOOR, "Coaching"),
            handoff_response("Coaching", FRONT_DOOR, with_text=False),
            handoff_response(FRONT_DOOR, "Coaching"),
            text_response("Coaching", "What is your target role?"),
        ]
        client = self.make_client(responses)
        agent = CandidateSupportDeskAgent(build_workflow(client), name=WORKFLOW_NAME)
        await self.run_turn(agent, "Hi")
        result = await self.run_turn(agent, "What skills do I need to study?")
        self.assertIn("#####Coaching#####", result.text)
        self.assertFalse(responses)
        tool_choices = [str(call.kwargs["options"].get("tool_choice")) for call in client._inner_get_response.call_args_list]
        self.assertIn("none", tool_choices[-1])
        self.assertNotIn("none", tool_choices[1])

    async def test_route_again_after_returning_to_the_menu(self):
        responses = [
            handoff_response(FRONT_DOOR, "Status"),
            text_response("Status", "What is your application reference?"),
            handoff_response("Status", FRONT_DOOR),
            handoff_response(FRONT_DOOR, "Scheduling"),
            text_response("Scheduling", "What dates work for you?"),
        ]
        client = self.make_client(responses)
        agent = CandidateSupportDeskAgent(build_workflow(client), name=WORKFLOW_NAME)
        await self.run_turn(agent, "Hi")
        await self.run_turn(agent, "What is my application status?")
        menu = await self.run_turn(agent, "Main menu please")
        self.assertIn("Welcome to Candidate Support Desk", menu.text)
        scheduling = await self.run_turn(agent, "I want to schedule an interview")
        self.assertIn("#####Scheduling#####", scheduling.text)
        self.assertFalse(responses)

    async def test_hosted_conversation_continues_and_restarts_after_exit(self):
        responses = [
            handoff_response(FRONT_DOOR, "Status"),
            text_response("Status", "Your interview is at the final stage."),
            handoff_response("Status", "Scheduling"),
            text_response("Scheduling", "What dates work for you?"),
            handoff_response(FRONT_DOOR, "Feedback", with_text=False),
            text_response("Feedback", "Please share the feedback you received."),
        ]
        client = self.make_client(responses)
        storage = InMemoryCheckpointStorage()
        agent = CandidateSupportDeskAgent(
            build_workflow(client), workflow_factory=lambda: build_workflow(client), name=WORKFLOW_NAME
        )

        async def hosted_turn(text: str) -> AgentResponse:
            # Mirror the Responses host: rebuild, restore the latest checkpoint, then send input.
            agent.reset_workflow()
            latest = await storage.get_latest(workflow_name=WORKFLOW_NAME)
            if latest is not None:
                async for _ in agent.run(
                    stream=True, checkpoint_id=latest.checkpoint_id, checkpoint_storage=storage
                ):
                    pass
            updates = [update async for update in agent.run(text, stream=True, checkpoint_storage=storage)]
            return AgentResponse.from_updates(updates)

        self.assertIn("#####Status#####", (await hosted_turn("What is my interview status?")).text)
        self.assertIn("#####Scheduling#####", (await hosted_turn("I want to book an interview")).text)
        self.assertIn("Goodbye", (await hosted_turn("Exit")).text)
        # A new conversation starts with new agent sessions on the service.
        self.open_calls.clear()
        feedback = await hosted_turn("I want to understand my feedback")
        self.assertIn("#####Feedback#####", feedback.text)
        self.assertFalse(responses)


if __name__ == "__main__":
    unittest.main()
