# mynewagentmcprest

A copy of `mynewagentmcp` with a REST client agent added to the native Google
ADK `Workflow` graph. Each agent remains in its own file.

```text
mynewagentmcprest\
    agent.py                     # Workflow and join node
    config.py                    # Shared model
    requirements.txt             # ADK with MCP support
    agents\
        planner.py
        researcher.py
        feasibility_analyst.py
        mcp_client_agent.py
        rest_client_agent.py
        writer.py
        reviewer.py
```

```mermaid
flowchart LR
    START --> planner
    planner --> researcher
    planner --> feasibility_analyst
    planner --> mcp_client_agent
    planner --> rest_client_agent
    researcher --> combine_findings
    feasibility_analyst --> combine_findings
    mcp_client_agent --> combine_findings
    rest_client_agent --> combine_findings
    combine_findings --> writer
    writer --> reviewer
```

The four specialists run concurrently. `combine_findings` waits for all four,
logs their names, and passes their outputs to the writer. The reviewer produces
the final answer. The internal workflow name remains `root_agent`.
`flowchart_mermaid_script.txt` includes the MCP and REST interactions; the
rendered diagram is available in [Flowchart.png](Flowchart.png).

The MCP agent uses ADK's `McpToolset` with streamable HTTP at
`https://mcp.deepwiki.com/mcp`. Each run calls `ask_wiki_question` with the
fixed repository `python/cpython` and question `What is the Python with-as
command?`. Model-supplied arguments are replaced before the call.

The REST agent calls its `get_sample_todo` tool once per run. It performs a
GET to `https://jsonplaceholder.typicode.com/todos/1` and reports the sample
todo's user ID, ID, title, and completion status. The URL and request are fixed;
the user's request is not sent to JSONPlaceholder. The writer uses the MCP
and REST results only when relevant, and treats the todo as sample data, not
information about the user. Missing tools, failed requests, malformed responses,
or skipped lookups fail the workflow rather than inventing results. Both
services receive a request on every run.

## Run

From the repository root, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r mynewagentmcprest\requirements.txt
.\.venv\Scripts\adk.exe web .
```

Select **mynewagentmcprest** in the web UI. For the terminal interface:

```powershell
.\.venv\Scripts\adk.exe run mynewagentmcprest
```

Use the workspace `.env` with Google API credentials. DeepWiki and
JSONPlaceholder require network access but no API keys.

## Execution trace

```powershell
.\.venv\Scripts\adk.exe run --log_level debug mynewagentmcprest
```

The command prints the log file path at startup. In a second PowerShell
window, replace the placeholder with that path:

```powershell
Get-Content '<log file path>' -Wait |
    Select-String 'node root_agent@\S+ (started|end)\.|combine_findings received|DeepWiki MCP tool|JSONPlaceholder'
```

Debug logs may contain prompts and model responses; avoid publishing them.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagentmcprest\tests -v
```

These checks use fake models and tools to exercise the graph without API calls.
