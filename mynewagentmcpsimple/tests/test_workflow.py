import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import importlib
from pathlib import Path
from typing import Any
import unittest
from unittest.mock import patch

from google.adk.agents.llm_agent import Agent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.cli.utils.graph_serialization import serialize_node
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.workflow import FunctionNode
from google.genai import types as genai_types
from mcp import types as mcp_types

from mynewagentmcpsimple.agent import root_agent
from mynewagentmcpsimple.nodes.mcp_client import (
    DEEPWIKI_URL,
    QUESTION,
    REPOSITORY,
    REQUEST_TIMEOUT,
    TOOL_NAME,
    mcp_client,
)


client_module = importlib.import_module('mynewagentmcpsimple.nodes.mcp_client')


@dataclass
class Probe:
    """Test-only data container for observing workflow execution."""

    inputs: dict[str, str] = field(default_factory=dict)
    model_calls: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    started_branches: set[str] = field(default_factory=set)
    branches_started: asyncio.Event = field(default_factory=asyncio.Event)


# Test helper: synchronizes the three parallel workflow branches.
async def start_branch(probe: Probe, name: str) -> None:
    probe.started_branches.add(name)
    if probe.started_branches == {'researcher', 'feasibility_analyst', 'mcp_client'}:
        probe.branches_started.set()
    await asyncio.wait_for(probe.branches_started.wait(), timeout=5)


class FakeModel(BaseLlm):
    """Test-only model that records the input to each LLM agent."""

    stage: str
    probe: Probe

    # Fake model implementation: records inputs and checks branch completion before writing.
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        incoming = '\n'.join(
            part.text
            for content in llm_request.contents
            for part in content.parts or []
            if part.text
        )
        self.probe.inputs[self.stage] = incoming
        self.probe.model_calls.append(self.stage)
        if self.stage in {'researcher', 'feasibility_analyst'}:
            await start_branch(self.probe, self.stage)
        if self.stage == 'writer' and not {
            'researcher', 'feasibility_analyst', 'mcp_client'
        }.issubset(self.probe.completed):
            raise AssertionError('Writer ran before all branches completed')
        self.probe.completed.append(self.stage)
        yield LlmResponse(
            content=genai_types.Content(
                role='model',
                parts=[genai_types.Part(text=f'{self.stage} result: {incoming}')],
            )
        )


class FakeMcpServer:
    """Test-only MCP transport and session; no network calls are made."""

    # Initializer: prepares configurable responses and call tracking for the fake server.
    def __init__(self, probe: Probe | None = None):
        self.probe = probe
        self.read_stream = object()
        self.write_stream = object()
        self.urls: list[str] = []
        self.timeouts: list[float] = []
        self.cursors: list[str | None] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.lifecycle: list[str] = []
        self.pages: dict[str | None, tuple[list[str], str | None]] = {
            None: ([TOOL_NAME], None)
        }
        self.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='MCP_OFFLINE_RESULT')]
        )
        self.call_error: Exception | None = None

    # Fake transport context manager: records its lifecycle and synchronizes the branch.
    @asynccontextmanager
    async def transport(self, url: str):
        self.urls.append(url)
        self.lifecycle.append('transport_enter')
        if self.probe is not None:
            await start_branch(self.probe, 'mcp_client')
        try:
            yield self.read_stream, self.write_stream
        finally:
            self.lifecycle.append('transport_exit')

    # Fake session factory: validates transport streams and records the timeout.
    def session(self, read_stream, write_stream, *, read_timeout_seconds):
        if read_stream is not self.read_stream or write_stream is not self.write_stream:
            raise AssertionError('The session did not receive the transport streams')
        self.timeouts.append(read_timeout_seconds)
        return FakeMcpSession(self)


class FakeMcpSession:
    """Test-only session implementing the MCP operations used by the node."""

    # Initializer: associates the fake session with its server.
    def __init__(self, server: FakeMcpServer):
        self.server = server

    # Async context entry: records when the fake session opens.
    async def __aenter__(self):
        self.server.lifecycle.append('session_enter')
        return self

    # Async context exit: records closure and successful MCP branch completion.
    async def __aexit__(self, exc_type, exc, tb):
        self.server.lifecycle.append('session_exit')
        if (
            self.server.probe is not None
            and exc_type is None
            and self.server.calls
            and not self.server.response.is_error
        ):
            self.server.probe.completed.append('mcp_client')

    # Fake MCP operation: records session initialization.
    async def initialize(self):
        self.server.lifecycle.append('initialize')

    # Fake MCP operation: returns the configured page of tool names.
    async def list_tools(self, *, params=None):
        cursor = params.cursor if params is not None else None
        self.server.cursors.append(cursor)
        names, next_cursor = self.server.pages[cursor]
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(name=name, inputSchema={'type': 'object'})
                for name in names
            ],
            nextCursor=next_cursor,
        )

    # Fake MCP operation: records the call and returns or raises its configured result.
    async def call_tool(self, name, arguments=None):
        self.server.calls.append((name, arguments))
        if self.server.call_error is not None:
            raise self.server.call_error
        return self.server.response


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    """Integration-style checks for graph structure and MCP execution."""

    def test_graph_shape_and_web_serialization(self):
        """Test function: verifies graph edges and the non-LLM node type."""
        graph = root_agent.graph
        self.assertIsNotNone(graph)
        self.assertEqual(root_agent.name, 'root_agent')
        self.assertEqual(
            {(edge.from_node.name, edge.to_node.name) for edge in graph.edges},
            {
                ('__START__', 'planner'),
                ('planner', 'researcher'),
                ('planner', 'feasibility_analyst'),
                ('planner', 'mcp_client'),
                ('researcher', 'combine_findings'),
                ('feasibility_analyst', 'combine_findings'),
                ('mcp_client', 'combine_findings'),
                ('combine_findings', 'writer'),
                ('writer', 'reviewer'),
            },
        )
        nodes = {node.name: node for node in graph.nodes}
        self.assertIsInstance(nodes['mcp_client'], FunctionNode)
        self.assertNotIsInstance(nodes['mcp_client'], Agent)
        self.assertEqual(sum(isinstance(node, Agent) for node in graph.nodes), 5)
        serialized = serialize_node(root_agent)
        self.assertEqual(serialized['type'], 'workflow')
        self.assertEqual(len(serialized['graph']['edges']), 9)

    def test_agents_are_in_separate_modules(self):
        """Test function: verifies each LLM agent has its own file."""
        nodes = {node.name: node for node in root_agent.graph.nodes}
        for name in ('planner', 'researcher', 'feasibility_analyst', 'writer', 'reviewer'):
            with self.subTest(agent=name):
                module = importlib.import_module(f'mynewagentmcpsimple.agents.{name}')
                agent = getattr(module, name)
                self.assertIsInstance(agent, Agent)
                self.assertEqual(nodes[name].instruction, agent.instruction)

    def test_adk_loads_project(self):
        """Test function: verifies standard ADK project discovery."""
        agents_dir = Path(__file__).resolve().parents[2]
        loaded = AgentLoader(str(agents_dir)).load_agent('mynewagentmcpsimple')
        self.assertIs(loaded, root_agent)

    def test_fixed_deepwiki_request(self):
        """Test function: verifies the exact server, tool, and question."""
        self.assertEqual(DEEPWIKI_URL, 'https://mcp.deepwiki.com/mcp')
        self.assertEqual(TOOL_NAME, 'ask_wiki_question')
        self.assertEqual(REPOSITORY, 'python/cpython')
        self.assertEqual(QUESTION, 'What is the Python with-as command?')

    async def test_parallel_join_and_fresh_inputs_on_each_turn(self):
        """Async test function: checks concurrency, joining, and repeated runs."""
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcpsimple')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcpsimple', user_id='test_user'
        )
        for prompt in ('WORKSHOP_REQUEST', 'GARDEN_REQUEST'):
            with self.subTest(prompt=prompt):
                probe = Probe()
                server = FakeMcpServer(probe)
                for node in workflow.graph.nodes:
                    if isinstance(node, Agent):
                        node.model = FakeModel(
                            model='offline-test', stage=node.name, probe=probe
                        )
                with (
                    patch.object(client_module, 'streamable_http_client', server.transport),
                    patch.object(client_module, 'ClientSession', server.session),
                    self.assertLogs('mynewagentmcpsimple.agent', level='INFO') as logs,
                ):
                    events = [
                        event
                        async for event in runner.run_async(
                            user_id='test_user',
                            session_id=session.id,
                            new_message=genai_types.Content(
                                role='user', parts=[genai_types.Part(text=prompt)]
                            ),
                        )
                    ]
                self.assertTrue(
                    any(
                        'combine_findings received outputs from:' in message
                        and 'researcher' in message
                        and 'feasibility_analyst' in message
                        and 'mcp_client' in message
                        for message in logs.output
                    )
                )
                self.assertEqual(probe.completed[0], 'planner')
                self.assertEqual(probe.completed[-2:], ['writer', 'reviewer'])
                self.assertEqual(
                    probe.started_branches,
                    {'researcher', 'feasibility_analyst', 'mcp_client'},
                )
                self.assertCountEqual(
                    probe.model_calls,
                    ['planner', 'researcher', 'feasibility_analyst', 'writer', 'reviewer'],
                )
                self.assertEqual(server.urls, [DEEPWIKI_URL])
                self.assertEqual(server.timeouts, [REQUEST_TIMEOUT])
                self.assertEqual(
                    server.calls,
                    [(TOOL_NAME, {'repoName': REPOSITORY, 'question': QUESTION})],
                )
                self.assertEqual(
                    server.lifecycle,
                    ['transport_enter', 'session_enter', 'initialize',
                     'session_exit', 'transport_exit'],
                )
                for branch in ('researcher', 'feasibility_analyst', 'mcp_client'):
                    self.assertIn(branch, probe.inputs['writer'])
                self.assertIn('MCP_OFFLINE_RESULT', probe.inputs['writer'])
                self.assertIn('writer result:', probe.inputs['reviewer'])
                for incoming in probe.inputs.values():
                    self.assertIn(prompt, incoming)
                    if prompt == 'GARDEN_REQUEST':
                        self.assertNotIn('WORKSHOP_REQUEST', incoming)
                self.assertTrue(
                    any(
                        event.content
                        and any(
                            part.text and part.text.startswith('reviewer result:')
                            for part in event.content.parts or []
                        )
                        for event in events
                    )
                )

    # Test helper: runs the MCP node with the fake server and transport.
    async def run_client(self, server: FakeMcpServer) -> str:
        with (
            patch.object(client_module, 'streamable_http_client', server.transport),
            patch.object(client_module, 'ClientSession', server.session),
        ):
            return await mcp_client()

    async def test_client_discovers_paginated_tools_and_calls_fixed_question(self):
        """Async test function: checks direct SDK discovery and tool arguments."""
        server = FakeMcpServer()
        server.pages = {
            None: (['another_tool'], 'next-page'),
            'next-page': ([TOOL_NAME], None),
        }
        self.assertEqual(await self.run_client(server), 'MCP_OFFLINE_RESULT')
        self.assertEqual(server.cursors, [None, 'next-page'])
        self.assertEqual(server.urls, [DEEPWIKI_URL])
        self.assertEqual(server.timeouts, [REQUEST_TIMEOUT])
        self.assertEqual(
            server.calls,
            [(TOOL_NAME, {'repoName': REPOSITORY, 'question': QUESTION})],
        )
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_client_preserves_all_nonempty_text_parts(self):
        """Async test function: retains the answer and any source links."""
        server = FakeMcpServer()
        server.response = mcp_types.CallToolResult(
            content=[
                mcp_types.TextContent(type='text', text='Answer'),
                mcp_types.TextContent(type='text', text='   '),
                mcp_types.TextContent(type='text', text='https://example.com/source'),
            ]
        )
        self.assertEqual(
            await self.run_client(server), 'Answer\n\nhttps://example.com/source'
        )

    async def test_missing_tool_is_reported(self):
        """Async test function: a missing tool must not produce an answer."""
        server = FakeMcpServer()
        server.pages = {None: (['another_tool'], None)}
        with self.assertRaisesRegex(RuntimeError, 'is unavailable'):
            await self.run_client(server)
        self.assertEqual(server.calls, [])
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_repeated_discovery_cursor_is_reported(self):
        """Async test function: rejects an invalid pagination loop."""
        server = FakeMcpServer()
        server.pages = {None: ([], 'same'), 'same': ([], 'same')}
        with self.assertRaisesRegex(RuntimeError, 'repeated a cursor'):
            await self.run_client(server)
        self.assertEqual(server.calls, [])
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_mcp_error_is_reported(self):
        """Async test function: surfaces an error returned by DeepWiki."""
        server = FakeMcpServer()
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='Tool failure')],
            isError=True,
        )
        with self.assertRaisesRegex(RuntimeError, 'DeepWiki MCP tool failed: Tool failure'):
            await self.run_client(server)
        self.assertEqual(len(server.calls), 1)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_empty_mcp_answer_is_reported(self):
        """Async test function: rejects a response without meaningful text."""
        server = FakeMcpServer()
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='  ')]
        )
        with self.assertRaisesRegex(RuntimeError, 'returned no text answer'):
            await self.run_client(server)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_connection_error_is_not_hidden(self):
        """Async test function: propagates transport errors and closes resources."""
        server = FakeMcpServer()
        server.call_error = ConnectionError('MCP connection lost')
        with self.assertRaisesRegex(ConnectionError, 'MCP connection lost'):
            await self.run_client(server)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    async def test_tool_error_stops_workflow_before_writer(self):
        """Async test function: a failed MCP branch prevents synthesis."""
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcpsimple')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcpsimple', user_id='test_user'
        )
        probe = Probe()
        server = FakeMcpServer(probe)
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='Tool failure')],
            isError=True,
        )
        for node in workflow.graph.nodes:
            if isinstance(node, Agent):
                node.model = FakeModel(model='offline-test', stage=node.name, probe=probe)
        with (
            patch.object(client_module, 'streamable_http_client', server.transport),
            patch.object(client_module, 'ClientSession', server.session),
            self.assertLogs('google_adk', level='ERROR'),
        ):
            with self.assertRaisesRegex(RuntimeError, 'DeepWiki MCP tool failed'):
                async for _ in runner.run_async(
                    user_id='test_user',
                    session_id=session.id,
                    new_message=genai_types.Content(
                        role='user', parts=[genai_types.Part(text='test request')]
                    ),
                ):
                    pass
        self.assertNotIn('writer', probe.model_calls)
        self.assertNotIn('reviewer', probe.model_calls)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])


if __name__ == '__main__':
    unittest.main()
