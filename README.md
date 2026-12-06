# Multi-Agent Workflows (Responses Protocol)

Three [Agent Framework](https://github.com/microsoft/agent-framework) workflow samples hosted on Microsoft Foundry using the **Responses protocol**: parallel resume/job analysis, a moderated fit-score review, and multi-turn candidate support. Candidate Support Desk includes FrontDoor, Status, Scheduling, Coaching, and Feedback. Every agent can transfer control directly to any other agent, with shared conversation history.

> Use a model that supports local function calling. Handoffs invoke generated `handoff_to_<agent>` tools; announcing a transfer in text does not transfer control.

## Sample files

The [agent source folder](src/agent-framework-workflows-responses) contains three independent workflow samples. Each is hosted on Foundry with the Responses protocol.

| File | Pattern | What it does |
|------|---------|--------------|
| [resume-job-fit.py](src/agent-framework-workflows-responses/resume-job-fit.py) | Sequential, fan-out/fan-in, and conditional edges | Takes a resume and a job description. A splitter sends them in parallel to ResumeParser, JobDescriptionAgent, and TransferableSkillsAgent. MatchingAgent combines their results into a structured fit report with a fit score. If the score meets the threshold, GapAnalyzer suggests learning resources using the Microsoft Learn MCP tool; otherwise the fit report is returned. |
| [fit-score-review-panel.py](src/agent-framework-workflows-responses/fit-score-review-panel.py) | Group chat orchestration | Checks that the input contains both a resume and a job description, and asks the user to resubmit if not. An Orchestrator then runs a review panel in which Matcher, Skeptic, and Advocate debate the candidate's fit, and HiringManager gives the final decision. Each speaker's output is shown in a named `#####Name#####` block. |
| [candidate-support-desk.py](src/agent-framework-workflows-responses/candidate-support-desk.py) | Handoff orchestration | Multi-turn candidate support chat in which FrontDoor routes the user to Status, Scheduling, Coaching, or Feedback, and every agent can hand off to any other agent. Described in detail below. |

> **To run a sample, rename it to `main.py`.** The [Dockerfile](src/agent-framework-workflows-responses/Dockerfile), the F5 debug configuration, and the commands below all start `main.py`. Only one sample can be `main.py` at a time. For example, rename `candidate-support-desk.py` to `main.py` before running, testing, or deploying the Candidate Support Desk. The offline tests in `tests/` also import `main`, so they work only while `candidate-support-desk.py` is named `main.py`.

## Resume Job-Fit

### How it works

Submit a resume and job description together in one message, using `RESUME:` and `JOB DESCRIPTION:` labels. The Splitter checks that both are present; if either is missing, it asks for the combined format and stops before calling any model.

Three agents then work in parallel: ResumeParser extracts the candidate's profile and evidence, JobDescriptionAgent extracts role requirements, and TransferableSkillsAgent finds evidence-backed partial matches where the resume uses different wording. MatchingAgent combines those results into a structured report with a score out of 100 (Required Skills 40, Experience 25, Certifications 15, Preferred Skills 10, and Domain Alignment 10), matched and missing skills, partial matches, and experience and certification alignment.

The score controls whether a learning plan is generated. At 40 or higher, GapAnalyzer uses the Microsoft Learn MCP tool to find resources for high- and medium-priority gaps, then returns a detailed learning roadmap. Below 40, the workflow returns the fit report without making Learn calls or generating a roadmap. If no gaps are found, the roadmap confirms that rather than inventing new ones. The workflow scores evidence from the supplied resume and job description; it does not verify candidate claims.

See [resume-job-fit.py](src/agent-framework-workflows-responses/resume-job-fit.py) for the workflow graph, scoring rubric, and roadmap instructions.

## Fit Score Review Panel

### How it works

Like Resume Job-Fit, this sample requires a resume and job description in one message. Input validation happens before the panel starts; if either item is missing, the workflow asks for a resubmission without making model calls.

The group chat starts with Matcher, which produces an initial fit score and concise evidence-based report. Skeptic challenges unsupported claims, inflated partial matches, and potential bias; Advocate identifies supported transferable skills and argues for missed credit. Matcher responds to each review with a revised score or an evidence-based explanation for no change. Both reviewers speak before HiringManager weighs the discussion and gives a final fit score; the manager does not make a hire/no-hire decision. The panel is moderated to alternate reviewers and has a 12-round limit.

Each speaker's output is shown in a named block, along with the Orchestrator's stated reason for selecting the next speaker. The report is based only on evidence in the provided resume and job description; the panel does not verify candidate claims.

See [fit-score-review-panel.py](src/agent-framework-workflows-responses/fit-score-review-panel.py) for the panel roles, speaking order, and input validation.

## Candidate Support Desk

### How it works

Five `Agent` instances share a `FoundryChatClient`. Each named handoff executor registers tools for the other four agents. Mesh edges synchronize history and deliver handoffs; edges alone do not register handoff tools. FrontDoor is a pure router: it shows a fixed menu without calling the model when the user greets it (for example "Hi") or asks for the "menu" or to "start over"; any other message, including the first one, is routed straight to a specialist. Every FrontDoor model call uses `tool_choice="required"`, so it always hands off instead of answering itself. Specialists retain control for follow-up questions, but transfer a clear topic change immediately without requiring answers to earlier questions. To prevent ping-pong loops, a specialist that is handed back a request without a new user message must answer it itself (its model call runs with `tool_choice="none"`).

The Responses adapter accepts ordinary chat replies to pending input requests. For providers that require a trailing user turn, the executor uses an invocation-only continuation message without adding it to shared history. Empty responses without tool calls raise an explicit error rather than silently waiting for another message. See [candidate-support-desk.py](src/agent-framework-workflows-responses/candidate-support-desk.py) and the [Microsoft Learn handoff guide](https://learn.microsoft.com/agent-framework/workflows/orchestrations/handoff?pivots=programming-language-python).

To exercise topic changes, send an initial greeting, ask about application status, then say "I want to schedule an interview" and "I need career advice". Expect Status -> Scheduling -> Coaching, even if a previous specialist was waiting for details. The demo has no database or calendar integration. `Exit`, `Goodbye`, or `Done` ends the conversation; the next message starts a new one. Specialist answers never end the conversation, so the next message always reaches the active specialist, which can hand off.

Run the offline regression tests from the agent source directory with `uv run --no-sync python -m unittest discover -s tests`.

## Option 1: Azure Developer CLI (`azd`)

<details>
<summary><strong>Show steps</strong></summary>

### Prerequisites

1. **Azure Developer CLI (`azd`)** — [Install azd](https://learn.microsoft.com/en-us/azure/developer/azure-developer-cli/install-azd)
2. Install the AI agent extension:
   ```bash
   azd ext install microsoft.foundry
   ```
3. Authenticate:
   ```bash
   azd auth login
   ```

### Initialize the agent project

No cloning required. Create a new folder and initialize from the manifest:

```bash
mkdir my-workflow-agent && cd my-workflow-agent

azd ai agent init -m https://github.com/microsoft-foundry/foundry-samples/blob/main/samples/python/hosted-agents/agent-framework/responses/05-workflows/azure.yaml
```

Follow the prompts to configure your Foundry project and model deployment. If you don't have an existing Foundry project, `azd ai agent init` will guide you through creating one.

### Provision Azure resources (if needed)

If you don't already have a Foundry project and model deployment:

```bash
azd provision
```

### Run the agent locally

```bash
azd ai agent run
```

The agent host will start on `http://localhost:8088`.

### Invoke the local agent

In a separate terminal, from the project directory:

```bash
azd ai agent invoke --local "Hello"
```

### Deploy to Foundry

Once tested locally, deploy to Microsoft Foundry:

```bash
azd deploy
```

For the full deployment guide, see [Deploy a hosted agent](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/deploy-hosted-agent).

### Invoke the deployed agent

```bash
azd ai agent invoke "Hello"
```

</details>

## Option 2: VS Code (Foundry Toolkit)

### Prerequisites

1. **VS Code** with the **[Foundry Toolkit](https://marketplace.visualstudio.com/items?itemName=ms-windows-ai-studio.windows-ai-studio)** extension installed.
2. For debugging Python in VS Code, install the **[Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python)** extension pack.
3. **Python 3.13 or later** and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed outside the project virtual environment.

### Set up the Python virtual environment

- Create and synchronize the locked environment:

  ```bash
   uv sync --frozen
  ```
- Open the Command Palette (`Ctrl+Shift+P`), run **Python: Select Interpreter**, and select the `.venv` created by uv.

### Run and debug the agent

Press **F5** to start the agent. The agent starts and the **Agent Inspector** opens automatically. Chat with the agent in the Inspector.

### Or run manually, then open the Inspector

1. Set the required environment variables and sign in to Azure with the Azure CLI (`az login`).
2. Start the agent: `uv run --no-sync python main.py` (listens on `http://localhost:8088`).
3. Command Palette (`Ctrl+Shift+P`) → **Foundry Toolkit: Open Agent Inspector**, then send a message to test.

### Deploy to Foundry

1. Open the Command Palette (`Ctrl+Shift+P`) and run **Foundry Toolkit: Deploy Hosted Agent**. The extension opens a **Deploy Hosted Agent** wizard and reads `agent.yaml` to auto-populate settings.
2. If prompted, complete **Foundry Project Setup** to select subscription and project.
3. On the **Basics** tab, choose deployment method (**Code** or **Container**) and confirm the agent name.
4. On **Review + Deploy**, confirm runtime details, pick **CPU and Memory** size, and click **Deploy**.
5. After deployment, invoke the agent in the Agent Playground and stream live logs from the **Logs** tab.

## Next steps

- [Quickstart: Create a hosted agent](https://learn.microsoft.com/en-us/azure/foundry/agents/quickstarts/quickstart-hosted-agent) — end-to-end walkthrough using `azd`
- [Agent Framework workflows](https://learn.microsoft.com/en-us/agent-framework/workflows/) — learn more about building workflows
- [Workflow as an agent](https://learn.microsoft.com/en-us/agent-framework/workflows/as-agents?pivots=programming-language-python) — serving workflows via the Responses protocol
- [Manage hosted agents](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/manage-hosted-agent) — monitor and manage deployed agents
- [Basic agent](https://github.com/microsoft-foundry/foundry-samples/tree/41131c1cf192b455b22be28a3866089d149f4b9a/samples/python/hosted-agents/agent-framework/responses/01-basic/) — minimal agent with no tools
- [Declarative workflows](https://github.com/microsoft-foundry/foundry-samples/tree/41131c1cf192b455b22be28a3866089d149f4b9a/samples/python/hosted-agents/agent-framework/responses/06-declarative-customer-support/) — YAML-defined workflow with multi-turn routing
