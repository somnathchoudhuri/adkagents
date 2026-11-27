import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from google.adk.agents.llm_agent import Agent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.cli.utils.graph_serialization import serialize_node
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.workflow import FunctionNode, START, Workflow
from google.genai import types as genai_types
from mcp import types as mcp_types

from mynewagentmcprestsimple.agent import root_agent
from mynewagentmcprestsimple.nodes.mcp_client import (
    DEEPWIKI_URL,
    QUESTION,
    REPOSITORY,
    REQUEST_TIMEOUT,
    TOOL_NAME,
    mcp_client,
)
from mynewagentmcprestsimple.nodes.rest_client import REST_URL, rest_client


mcp_module = importlib.import_module('mynewagentmcprestsimple.nodes.mcp_client')
rest_module = importlib.import_module('mynewagentmcprestsimple.nodes.rest_client')
REST_RESULT = {
    'userId': 1,
    'id': 1,
    'title': 'REST_OFFLINE_RESULT',
    'completed': False,
}


@dataclass
class Probe:
    """Test-only data container for observing workflow execution."""

    inputs: dict[str, str] = field(default_factory=dict)
    model_calls: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    started_branches: set[str] = field(default_factory=set)
    branches_started: asyncio.Event = field(default_factory=asyncio.Event)
    loop: asyncio.AbstractEventLoop | None = None

    # Probe callback: records REST branch startup and checks the barrier.
    def mark_rest_started(self) -> None:
        self.started_branches.add('rest_client')
        self._release_branches_if_ready()

    # Probe callback: records completion of the REST branch.
    def mark_rest_completed(self) -> None:
        self.completed.append('rest_client')

    # Probe helper: releases the barrier once all parallel branches start.
    def _release_branches_if_ready(self) -> None:
        if self.started_branches == {
            'researcher', 'feasibility_analyst', 'mcp_client', 'rest_client'
        }:
            self.branches_started.set()


# Test helper: records a branch and waits for all parallel branches.
async def start_branch(probe: Probe, name: str) -> None:
    probe.started_branches.add(name)
    probe._release_branches_if_ready()
    await asyncio.wait_for(probe.branches_started.wait(), timeout=5)


class FakeModel(BaseLlm):
    """Test-only model that records the input to each LLM agent."""

    stage: str
    probe: Probe

    # Fake model method: records inputs and checks branch ordering.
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
            'researcher', 'feasibility_analyst', 'mcp_client', 'rest_client'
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

    # Initialize the fake server's responses and lifecycle observations.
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

    # Fake transport: records connection lifecycle and yields test streams.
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

    # Fake session factory: verifies transport streams and records the timeout.
    def session(self, read_stream, write_stream, *, read_timeout_seconds):
        if read_stream is not self.read_stream or write_stream is not self.write_stream:
            raise AssertionError('The session did not receive the transport streams')
        self.timeouts.append(read_timeout_seconds)
        return FakeMcpSession(self)


class FakeMcpSession:
    """Test-only session implementing the MCP operations used by the node."""

    # Initialize a fake session linked to the server's test state.
    def __init__(self, server: FakeMcpServer):
        self.server = server

    # Context manager entry: records that the MCP session opened.
    async def __aenter__(self):
        self.server.lifecycle.append('session_enter')
        return self

    # Context manager exit: records closure and successful branch completion.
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

    # Fake MCP operation: returns the configured page of tools.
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


class FakeHttpResponse:
    """Small context-managed response used by the mocked REST request."""

    # Initialize the fake HTTP response body and optional execution probe.
    def __init__(self, body: bytes, probe: Probe | None = None):
        self.body = body
        self.probe = probe

    # Context manager entry: supplies the fake response.
    def __enter__(self):
        return self

    # Context manager exit: leaves any exception unsuppressed.
    def __exit__(self, exc_type, exc, tb):
        return False

    # Fake response reader: returns the requested bytes and marks REST completion.
    def read(self, size: int = -1) -> bytes:
        if self.probe is not None and self.probe.loop is not None:
            self.probe.loop.call_soon_threadsafe(self.probe.mark_rest_completed)
        return self.body if size < 0 else self.body[:size]


# Test fixture helper: encodes the valid offline REST result.
def valid_rest_body() -> bytes:
    return json.dumps(REST_RESULT).encode()


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    """Integration-style checks for graph structure, REST, and MCP execution."""

    # Test: graph edges, non-LLM nodes, and serialized shape match the workflow.
    def test_graph_shape_and_non_llm_nodes(self):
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
                ('planner', 'rest_client'),
                ('researcher', 'combine_findings'),
                ('feasibility_analyst', 'combine_findings'),
                ('mcp_client', 'combine_findings'),
                ('rest_client', 'combine_findings'),
                ('combine_findings', 'writer'),
                ('writer', 'reviewer'),
            },
        )
        nodes = {node.name: node for node in graph.nodes}
        for name in ('mcp_client', 'rest_client'):
            self.assertIsInstance(nodes[name], FunctionNode)
            self.assertNotIsInstance(nodes[name], Agent)
        self.assertEqual(sum(isinstance(node, Agent) for node in graph.nodes), 5)
        serialized = serialize_node(root_agent)
        self.assertEqual(serialized['type'], 'workflow')
        self.assertEqual(len(serialized['graph']['edges']), 11)

    # Test: workflow agents match their separate module definitions.
    def test_agents_are_in_separate_modules(self):
        nodes = {node.name: node for node in root_agent.graph.nodes}
        for name in (
            'planner', 'researcher', 'feasibility_analyst', 'writer', 'reviewer'
        ):
            with self.subTest(agent=name):
                module = importlib.import_module(
                    f'mynewagentmcprestsimple.agents.{name}'
                )
                agent = getattr(module, name)
                self.assertIsInstance(agent, Agent)
                self.assertEqual(nodes[name].instruction, agent.instruction)

    # Test: ADK discovers the project root workflow.
    def test_adk_loads_project(self):
        agents_dir = Path(__file__).resolve().parents[2]
        loaded = AgentLoader(str(agents_dir)).load_agent('mynewagentmcprestsimple')
        self.assertIs(loaded, root_agent)

    # Test: DeepWiki uses the fixed endpoint, tool, repository, and question.
    def test_fixed_deepwiki_request(self):
        self.assertEqual(DEEPWIKI_URL, 'https://mcp.deepwiki.com/mcp')
        self.assertEqual(TOOL_NAME, 'ask_wiki_question')
        self.assertEqual(REPOSITORY, 'python/cpython')
        self.assertEqual(QUESTION, 'What is the Python with-as command?')

    # Test: the REST client uses the fixed endpoint.
    def test_fixed_rest_request(self):
        self.assertEqual(REST_URL, 'https://jsonplaceholder.typicode.com/todos/1')

    # Test: the REST node returns a validated fixed todo.
    async def test_rest_client_validates_and_returns_fixed_todo(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = valid_rest_body()
        with patch.object(rest_module, 'urlopen', return_value=response) as urlopen:
            result = await rest_client()
        self.assertEqual(result, REST_RESULT)
        self.assertEqual(set(result), {'userId', 'id', 'title', 'completed'})
        urlopen.assert_called_once_with(REST_URL, timeout=20)

    # Test: malformed REST bodies and invalid fields are rejected.
    async def test_rest_client_rejects_malformed_responses(self):
        malformed_bodies = (
            b'not-json',
            json.dumps({'userId': 1, 'id': 2, 'title': 'wrong id',
                        'completed': False}).encode(),
            json.dumps({'userId': 1, 'id': True, 'title': 'boolean id',
                        'completed': False}).encode(),
            json.dumps({'userId': True, 'id': 1, 'title': 'bad userId',
                        'completed': False}).encode(),
            json.dumps({'userId': 1, 'id': 1, 'title': '  ',
                        'completed': False}).encode(),
            json.dumps({'userId': 1, 'id': 1, 'title': 'bad completed',
                        'completed': 0}).encode(),
            json.dumps({'userId': 1, 'id': 1, 'title': 'missing completed'}).encode(),
        )
        for body in malformed_bodies:
            with self.subTest(body=body):
                response = MagicMock()
                response.__enter__.return_value.read.return_value = body
                with patch.object(rest_module, 'urlopen', return_value=response):
                    with self.assertRaises((ValueError, json.JSONDecodeError)):
                        await rest_client()

    # Test: oversized REST responses are rejected after a bounded read.
    async def test_rest_client_rejects_oversize_response(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'x' * 65537
        with patch.object(rest_module, 'urlopen', return_value=response):
            with self.assertRaisesRegex(ValueError, 'exceeds 65536 bytes'):
                await rest_client()
        response.__enter__.return_value.read.assert_called_once_with(65537)

    # Test: REST network errors reach the caller.
    async def test_rest_client_propagates_network_errors(self):
        with patch.object(
            rest_module, 'urlopen', side_effect=URLError('network unavailable')
        ) as urlopen:
            with self.assertRaisesRegex(URLError, 'network unavailable'):
                await rest_client()
        urlopen.assert_called_once_with(REST_URL, timeout=20)

    # Test: parallel branches join before writing and receive fresh turn inputs.
    async def test_parallel_join_rest_data_and_fresh_inputs_each_turn(self):
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcprestsimple')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcprestsimple', user_id='test_user'
        )
        for prompt in ('WORKSHOP_REQUEST', 'GARDEN_REQUEST'):
            with self.subTest(prompt=prompt):
                probe = Probe(loop=asyncio.get_running_loop())
                server = FakeMcpServer(probe)

                # HTTP stub: verifies the request and tracks the REST branch.
                def mock_urlopen(url: str, *, timeout: int):
                    self.assertEqual(url, REST_URL)
                    self.assertEqual(timeout, 20)
                    probe.loop.call_soon_threadsafe(probe.mark_rest_started)
                    return FakeHttpResponse(valid_rest_body(), probe)

                for node in workflow.graph.nodes:
                    if isinstance(node, Agent):
                        node.model = FakeModel(
                            model='offline-test', stage=node.name, probe=probe
                        )
                with (
                    patch.object(mcp_module, 'streamable_http_client', server.transport),
                    patch.object(mcp_module, 'ClientSession', server.session),
                    patch.object(rest_module, 'urlopen', side_effect=mock_urlopen),
                    self.assertLogs(
                        'mynewagentmcprestsimple.agent', level='INFO'
                    ) as logs,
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
                        and 'rest_client' in message
                        for message in logs.output
                    )
                )
                self.assertEqual(probe.completed[0], 'planner')
                self.assertEqual(probe.completed[-2:], ['writer', 'reviewer'])
                self.assertEqual(
                    probe.started_branches,
                    {'researcher', 'feasibility_analyst', 'mcp_client', 'rest_client'},
                )
                self.assertCountEqual(
                    probe.model_calls,
                    ['planner', 'researcher', 'feasibility_analyst', 'writer',
                     'reviewer'],
                )
                self.assertNotIn('mcp_client', probe.model_calls)
                self.assertNotIn('rest_client', probe.model_calls)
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
                for branch in (
                    'researcher', 'feasibility_analyst', 'mcp_client', 'rest_client'
                ):
                    self.assertIn(branch, probe.inputs['writer'])
                self.assertIn('MCP_OFFLINE_RESULT', probe.inputs['writer'])
                rest_output = json.loads(probe.inputs['writer'])['rest_client']
                self.assertEqual(rest_output, REST_RESULT)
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

    # Test helper: runs the MCP node against the fake server.
    async def run_client(self, server: FakeMcpServer) -> str:
        with (
            patch.object(mcp_module, 'streamable_http_client', server.transport),
            patch.object(mcp_module, 'ClientSession', server.session),
        ):
            return await mcp_client()

    # Test: paginated discovery finds and calls the fixed DeepWiki tool.
    async def test_client_discovers_paginated_tools_and_calls_fixed_question(self):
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

    # Test: the MCP node retains every nonempty text response part.
    async def test_client_preserves_all_nonempty_text_parts(self):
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

    # Test: a missing MCP tool fails without making a call.
    async def test_missing_tool_is_reported(self):
        server = FakeMcpServer()
        server.pages = {None: (['another_tool'], None)}
        with self.assertRaisesRegex(RuntimeError, 'is unavailable'):
            await self.run_client(server)
        self.assertEqual(server.calls, [])
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    # Test: repeated pagination cursors fail rather than loop forever.
    async def test_repeated_discovery_cursor_is_reported(self):
        server = FakeMcpServer()
        server.pages = {None: ([], 'same'), 'same': ([], 'same')}
        with self.assertRaisesRegex(RuntimeError, 'repeated a cursor'):
            await self.run_client(server)
        self.assertEqual(server.calls, [])
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    # Test: MCP tool errors are surfaced and the session closes.
    async def test_mcp_error_is_reported(self):
        server = FakeMcpServer()
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='Tool failure')],
            isError=True,
        )
        with self.assertRaisesRegex(RuntimeError, 'DeepWiki MCP tool failed: Tool failure'):
            await self.run_client(server)
        self.assertEqual(len(server.calls), 1)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    # Test: an MCP response without text is rejected.
    async def test_empty_mcp_answer_is_reported(self):
        server = FakeMcpServer()
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='  ')]
        )
        with self.assertRaisesRegex(RuntimeError, 'returned no text answer'):
            await self.run_client(server)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    # Test: MCP connection errors propagate and the session closes.
    async def test_connection_error_is_not_hidden(self):
        server = FakeMcpServer()
        server.call_error = ConnectionError('MCP connection lost')
        with self.assertRaisesRegex(ConnectionError, 'MCP connection lost'):
            await self.run_client(server)
        self.assertEqual(server.lifecycle[-2:], ['session_exit', 'transport_exit'])

    # Test: MCP failure prevents the writer and reviewer from running.
    async def test_tool_error_stops_workflow_before_writer(self):
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcprestsimple')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcprestsimple', user_id='test_user'
        )
        probe = Probe(loop=asyncio.get_running_loop())
        server = FakeMcpServer(probe)
        server.response = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text='Tool failure')],
            isError=True,
        )

        # HTTP stub: completes the REST branch while the MCP branch fails.
        def mock_urlopen(url: str, *, timeout: int):
            probe.loop.call_soon_threadsafe(probe.mark_rest_started)
            return FakeHttpResponse(valid_rest_body(), probe)

        for node in workflow.graph.nodes:
            if isinstance(node, Agent):
                node.model = FakeModel(model='offline-test', stage=node.name, probe=probe)
        with (
            patch.object(mcp_module, 'streamable_http_client', server.transport),
            patch.object(mcp_module, 'ClientSession', server.session),
            patch.object(rest_module, 'urlopen', side_effect=mock_urlopen),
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

    # Test: REST failure prevents the writer and reviewer from running.
    async def test_rest_error_stops_workflow_before_writer(self):
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcprestsimple')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcprestsimple', user_id='test_user'
        )
        probe = Probe(loop=asyncio.get_running_loop())
        server = FakeMcpServer(probe)

        # HTTP stub: marks REST startup and simulates a network failure.
        def failed_urlopen(url: str, *, timeout: int):
            probe.loop.call_soon_threadsafe(probe.mark_rest_started)
            raise URLError('REST network unavailable')

        for node in workflow.graph.nodes:
            if isinstance(node, Agent):
                node.model = FakeModel(model='offline-test', stage=node.name, probe=probe)
        with (
            patch.object(mcp_module, 'streamable_http_client', server.transport),
            patch.object(mcp_module, 'ClientSession', server.session),
            patch.object(rest_module, 'urlopen', side_effect=failed_urlopen),
            self.assertLogs('google_adk', level='ERROR'),
        ):
            with self.assertRaisesRegex(URLError, 'REST network unavailable'):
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


if __name__ == '__main__':
    unittest.main()
