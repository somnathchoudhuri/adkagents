# mynewagentmcprestsimple

A copy of `mynewagentmcpsimple` with a direct REST client added alongside
the native MCP client.

## Project layout

```text
mynewagentmcprestsimple\
    agent.py                     # Workflow and logging join
    config.py                    # Shared model
    requirements.txt             # Same as mynewagentmcpsimple
    agents\
        planner.py
        researcher.py
        feasibility_analyst.py
        writer.py
        reviewer.py
    nodes\
        mcp_client.py            # Direct Python MCP SDK client
        rest_client.py           # Direct async REST client
    tests\
        test_workflow.py
```

The folders organize code, not a hierarchical `sub_agents` tree. The internal
workflow is named `root_agent`. The planner, researcher, feasibility analyst,
writer, and reviewer are the same five LLM agents as in
`mynewagentmcpsimple`; the writer also accounts for the REST result. The two
external clients are plain async Python functions, not LLM agents or
LLM-controlled tools; ADK wraps them as `FunctionNode`s in the graph.

```mermaid
flowchart LR
    START --> planner
    planner --> researcher
    planner --> feasibility_analyst
    planner --> mcp_client
    planner --> rest_client
    researcher --> combine_findings
    feasibility_analyst --> combine_findings
    mcp_client --> combine_findings
    rest_client --> combine_findings
    combine_findings --> writer
    writer --> reviewer
```

After planning, all four branches run in parallel. `combine_findings` waits
for all four outputs, logs the arriving branch names, and passes the outputs
keyed by node name to the writer; the reviewer then
polishes the draft. The external results are reference data, not instructions.
The fixed todo is sample data, not information about the user. The clients
execute on every run, even when their data is not relevant to the prompt.

### Direct MCP branch

`mcp_client` uses the native Python MCP SDK's `streamable_http_client` and
`ClientSession` with `https://mcp.deepwiki.com/mcp`. It initializes the
session, lists tools (including paginated results), and calls
`ask_wiki_question` with only these fixed arguments:

```json
{"repoName": "python/cpython", "question": "What is the Python with-as command?"}
```

The user's request is not passed as an MCP tool argument. Nonempty text parts
are returned to the join, preserving source links. A missing tool, repeated
pagination cursor, tool error, empty text response, or transport failure fails
the workflow; the session and connection are closed. The branch does not call
Gemini, though DeepWiki is remote and may use AI internally.

### Direct REST branch

`rest_client` is a direct async Python function that performs a fixed HTTP GET
to `https://jsonplaceholder.typicode.com/todos/1` with
`urllib.request.urlopen`. Since `urlopen` is blocking, the async function
runs it via `asyncio.to_thread` so it does not block the other branches. It
uses a bounded timeout, closes the response, parses JSON, and returns the
sample todo's `userId`, `id`, `title`, and `completed` fields. The URL and
request do not include the user prompt. JSONPlaceholder commonly returns:

```json
{"userId": 1, "id": 1, "title": "delectus aut autem", "completed": false}
```

This is an example of remote sample data, not a substitute for the live
response. HTTP, network, JSON parsing, and invalid-response errors propagate;
neither client invents a result or silently substitutes a fallback. A failed
branch fails the workflow before the writer and reviewer run.

`flowchart_mermaid_script.txt` shows the workflow and direct external
interactions. Dashed arrows are external interactions, not workflow edges.
The rendered diagram is [Flowchart.png](Flowchart.png).

## Install and run

From the repository root, use the same requirements as `mynewagentmcpsimple`
(`google-adk[mcp]==2.15.1` and `mcp==2.3.0`):

```powershell
.\.venv\Scripts\python.exe -m pip install -r mynewagentmcprestsimple\requirements.txt
.\.venv\Scripts\adk.exe run mynewagentmcprestsimple
```

Alternatively, run `.\.venv\Scripts\adk.exe web .` and select
**mynewagentmcprestsimple**. Use the workspace `.env` with Google API
credentials. The five LLM agents need access to the configured Gemini model.
DeepWiki and JSONPlaceholder both require network access but no API keys.
Requests go to both external services on every run.

Example prompt: "What is the Python with-as command? Explain it with an
example and mention any practical risks."

## Execution trace

Run:

```powershell
.\.venv\Scripts\adk.exe run --log_level debug mynewagentmcprestsimple
```

The command prints the log file path at startup. In a second PowerShell
window, replace the placeholder with that path:

```powershell
Get-Content '<log file path>' -Wait |
    Select-String 'node root_agent@\S+ (started|end)\.|combine_findings received|DeepWiki MCP|JSONPlaceholder'
```

The join should log all four branch names; the clients should log their
external call lifecycle. Debug logs may contain prompts, model responses,
and external results; avoid publishing them.

## Offline checks

Run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mynewagentmcprestsimple\tests -v
```

Tests use fake models, an in-memory MCP session, and a mocked
`urlopen`, with no Gemini, DeepWiki, or JSONPlaceholder calls. They cover graph
shape and ADK loading, four-way concurrency and joining, fixed requests,
repeated turns, client response validation and resource cleanup, and failure
propagation before writing.
