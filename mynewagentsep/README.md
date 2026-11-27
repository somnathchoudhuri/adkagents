# mynewagentsep

A copy of `mynewagent` with each agent in a separate file. It uses the same
native Google ADK `Workflow` graph, model, instructions, and join logging.

```text
mynewagentsep\
    agent.py                     # Workflow and join node
    config.py                    # Shared model
    agents\
        planner.py
        researcher.py
        feasibility_analyst.py
        writer.py
        reviewer.py
```

The `agents` folder organizes code; it does not create a hierarchical
`sub_agents` tree. `agent.py` imports the agents and connects them with edges:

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

`flowchart_mermaid_script.txt` also identifies each agent's source file.
The rendered diagram is available in [Flowchart.png](Flowchart.png).

The specialists run concurrently. `combine_findings` waits for **both**,
logs their names, and passes their outputs to the writer. The reviewer
produces the final answer. The internal workflow name remains `root_agent`,
as in `mynewagent`.

## Run

From `C:\src\python\googleadk`, using the existing virtual environment:

```powershell
.\.venv\Scripts\adk.exe web .
```

Select **mynewagentsep** in the web UI. For the terminal interface:

```powershell
.\.venv\Scripts\adk.exe run mynewagentsep
```

Use the existing workspace `.env` with your Google API credentials; no
credentials or session databases are copied into this project.

Example prompt: "Plan a two-day beginner Python workshop for 12 people
with a small budget. Include activities, prerequisites, and risks."

The researcher uses model knowledge only, not live web searches. Expect
five model calls per request, with the two specialist calls in parallel.

## Execution trace

```powershell
.\.venv\Scripts\adk.exe run --log_level debug mynewagentsep
```

The command prints the log file path at startup. In a second PowerShell
window, replace the placeholder with that path:

```powershell
Get-Content '<log file path>' -Wait |
    Select-String 'node root_agent@\S+ (started|end)\.|combine_findings received'
```

Debug logs may contain prompts and model responses; avoid publishing them.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagentsep\tests -v
```

These checks use fake models to exercise graph execution without API calls.
