# mynewagent

A native Google ADK `Workflow` graph, not a hierarchical `sub_agents` tree.
It uses the graph API available in the installed `google-adk` 2.15.1 and
the same `gemini-3.8-flash` model as `myagent`.

```mermaid
flowchart LR
    START --> planner
    planner --> researcher
    planner --> feasibility_analyst
    researcher --> combine_findings
    feasibility_analyst --> combine_findings
    combine_findings --> writer
    writer --> reviewer
```

The two specialists run concurrently. `combine_findings` is a `JoinNode`
that waits for **both** and passes their outputs, keyed by agent name, to
the writer. The reviewer revises the draft into the final answer. Agents
use `single_turn` mode, with inputs passed along graph edges rather than
LLM-controlled transfers or shared output-state keys. Each stage preserves
the request details needed by the next stage.

## Run

From `C:\src\python\googleadk`, using the existing virtual environment:

```powershell
.\.venv\Scripts\adk.exe web .
```

Select **mynewagent** in the web UI. Its graph shows the fan-out and join.
For the terminal interface:

```powershell
.\.venv\Scripts\adk.exe run mynewagent
```

Use the existing workspace `.env` with your Google API credentials; no
credentials are copied into this project. `myagent` remains unchanged.

Example prompt: "Plan a two-day beginner Python workshop for 12 people
with a small budget. Include activities, prerequisites, and risks."

The researcher uses model knowledge only, not live web searches. Expect
five model calls per request, with the two specialist calls in parallel.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagent\tests -v
```

These checks use fake models to exercise graph execution without API calls.
