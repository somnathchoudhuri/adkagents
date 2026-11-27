# mynewagentmcpsimple

A copy of `mynewagentmcp` that calls DeepWiki from a Python function instead
of an MCP LLM agent. The other five LLM agents remain in separate files.

```text
mynewagentmcpsimple\
    agent.py                     # Workflow and join node
    config.py                    # Shared model
    requirements.txt             # ADK and Python MCP SDK
    agents\
        planner.py
        researcher.py
        feasibility_analyst.py
        writer.py
        reviewer.py
    nodes\
        mcp_client.py            # Direct Python MCP client function
```

The `agents` and `nodes` folders organize code; they do not create a
hierarchical `sub_agents` tree. `agent.py` connects the components:

```mermaid
flowchart LR
    START --> planner
    planner --> researcher
    planner --> feasibility_analyst
    planner --> mcp_client
    researcher --> combine_findings
    feasibility_analyst --> combine_findings
    mcp_client --> combine_findings
    combine_findings --> writer
    writer --> reviewer
```

`mcp_client` is a plain async Python function, not an LLM agent. When it
appears in the workflow edges, ADK wraps it in a `FunctionNode`. It runs
concurrently with the researcher and feasibility analyst, and
`combine_findings` waits for all three outputs before the writer starts.
The internal workflow name is `root_agent`.

The function uses the Python MCP SDK's `streamable_http_client` and
`ClientSession` to connect to `https://mcp.deepwiki.com/mcp`. It initializes
the session, lists the server's tools, and directly calls
`ask_wiki_question` with:

- `repoName`: `python/cpython` (DeepWiki requires a GitHub repository).
- `question`: `What is the Python with-as command?`

Only these fixed values are passed as tool arguments; the user's broader
request is not sent to DeepWiki as an argument. The function returns the
tool's text response to the join, and the writer uses it when relevant. A
missing tool, tool error, or response without text fails the workflow
explicitly. The session and connection are closed when the call finishes.

The MCP branch does not make Gemini calls; DeepWiki is still a remote service
and may use AI internally. The other five agents continue to use the
configured Gemini model.

`flowchart_mermaid_script.txt` shows the workflow and the direct MCP
interaction. Dashed arrows represent MCP calls, not workflow edges. The
rendered diagram is available in [Flowchart.png](Flowchart.png).

## Run

From `C:\src\python\googleadk`, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r mynewagentmcpsimple\requirements.txt
.\.venv\Scripts\adk.exe run mynewagentmcpsimple
```

Alternatively, run `.\.venv\Scripts\adk.exe web .` and select
**mynewagentmcpsimple**. Use the existing workspace `.env` with your Google
API credentials. DeepWiki is accessed over the network and does not require
an API key.

Example prompt: "What is the Python with-as command? Explain it with an
example and mention any practical risks."

## Execution trace

```powershell
.\.venv\Scripts\adk.exe run --log_level debug mynewagentmcpsimple
```

The command prints the log file path at startup. In a second PowerShell
window, replace the placeholder with that path:

```powershell
Get-Content '<log file path>' -Wait |
    Select-String 'node root_agent@\S+ (started|end)\.|combine_findings received|DeepWiki MCP'
```

The `mcp_client` node logs the discovered tool names and the start and end of
the DeepWiki call. Debug logs may contain prompts and model responses; avoid
publishing them.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagentmcpsimple\tests -v
```

The checks use fake models and an in-memory MCP session; they do not call
Gemini or DeepWiki.
