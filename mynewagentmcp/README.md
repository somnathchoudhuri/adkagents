# mynewagentmcp

A copy of `mynewagentsep` with a DeepWiki MCP agent added to the native
Google ADK `Workflow` graph. Each agent remains in its own file.

```text
mynewagentmcp\
    agent.py                     # Workflow and join node
    config.py                    # Shared model
    requirements.txt             # ADK with MCP support
    agents\
        planner.py
        researcher.py
        feasibility_analyst.py
        mcp_client_agent.py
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
    planner --> mcp_client_agent
    researcher --> combine_findings
    feasibility_analyst --> combine_findings
    mcp_client_agent --> combine_findings
    combine_findings --> writer
    writer --> reviewer
```

`flowchart_mermaid_script.txt` also shows the MCP tool discovery and call.
Its dashed arrows represent the MCP interaction, not workflow edges.
The rendered diagram is available in [Flowchart.png](Flowchart.png).

The three specialists run concurrently. `combine_findings` waits for **all
three**, logs their names, and passes their outputs to the writer. The
reviewer produces the final answer. The internal workflow name remains
`root_agent`, as in `mynewagentsep`.

The MCP agent uses ADK's `McpToolset` with streamable HTTP at
`https://mcp.deepwiki.com/mcp`. On every workflow run, it calls the
`ask_wiki_question` tool with:

- `repoName`: `python/cpython` (DeepWiki requires a GitHub repository).
- `question`: `What is the Python with-as command?`

The tool arguments are limited to this fixed repository and question;
model-supplied arguments are replaced before the call. The writer uses the
MCP answer when it is relevant to the user's request. If the tool is missing,
fails, or does not return a text answer, the workflow reports the error
rather than pretending the lookup succeeded.

## Run

From `C:\src\python\googleadk`, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r mynewagentmcp\requirements.txt
.\.venv\Scripts\adk.exe web .
```

Select **mynewagentmcp** in the web UI. For the terminal interface:

```powershell
.\.venv\Scripts\adk.exe run mynewagentmcp
```

Use the existing workspace `.env` with your Google API credentials; no
credentials or session databases are copied into this project. DeepWiki is
accessed over the network and does not require an API key.

Example prompt: "What is the Python with-as command? Explain it with an
example and mention any practical risks."

The researcher uses model knowledge only; the MCP agent makes the separate
DeepWiki request. Each run adds an MCP call and model turns to the original
workflow.

## Execution trace

```powershell
.\.venv\Scripts\adk.exe run --log_level debug mynewagentmcp
```

The command prints the log file path at startup. In a second PowerShell
window, replace the placeholder with that path:

```powershell
Get-Content '<log file path>' -Wait |
    Select-String 'node root_agent@\S+ (started|end)\.|combine_findings received|DeepWiki MCP tool'
```

Debug logs may contain prompts and model responses; avoid publishing them.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagentmcp\tests -v
```

These checks use fake models and an in-memory tool to exercise graph execution
and MCP call handling without API calls.
