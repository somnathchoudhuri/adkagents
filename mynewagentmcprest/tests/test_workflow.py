import asyncio
from collections.abc import AsyncGenerator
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
from google.adk.tools.function_tool import FunctionTool
from google.adk.workflow import START, Workflow
from google.genai import types

from mynewagentmcprest.agent import root_agent
from mynewagentmcprest.agents.mcp_client_agent import (
    DEEPWIKI_URL,
    QUESTION,
    REPOSITORY,
    TOOL_NAME,
    mcp_client_agent,
)
from mynewagentmcprest.agents.rest_client_agent import (
    REST_URL,
    TOOL_NAME as REST_TOOL_NAME,
    get_sample_todo,
    rest_client_agent,
)

REST_RESULT = {
    'userId': 1,
    'id': 1,
    'title': 'REST_OFFLINE_RESULT',
    'completed': False,
}


@dataclass
class Probe:
    """Test-only data container for observing fake-model execution."""

    inputs: dict[str, str] = field(default_factory=dict)
    completed: list[str] = field(default_factory=list)
    started_branches: set[str] = field(default_factory=set)
    branches_started: asyncio.Event = field(default_factory=asyncio.Event)
    mcp_calls: list[dict[str, str]] = field(default_factory=list)
    mcp_modes: list[types.FunctionCallingConfigMode] = field(default_factory=list)
    mcp_model_called: bool = False
    wait_for_branches: bool = True
    mcp_error: bool = False
    mcp_empty: bool = False
    skip_mcp_tool: bool = False
    rest_calls: int = 0
    rest_modes: list[types.FunctionCallingConfigMode] = field(default_factory=list)
    rest_model_called: bool = False
    skip_rest_tool: bool = False
    rest_error: bool = False
    rest_result: Any = field(default_factory=lambda: dict(REST_RESULT))


# Test helper: builds an offline DeepWiki tool backed by the probe.
def fake_deepwiki_tool(probe: Probe) -> FunctionTool:
    async def ask_wiki_question(repoName: str, question: str) -> dict[str, Any]:
        """Return a fake DeepWiki answer without accessing the network."""
        probe.mcp_calls.append({'repoName': repoName, 'question': question})
        return {
            'content': (
                [] if probe.mcp_empty
                else [{'type': 'text', 'text': 'MCP_OFFLINE_RESULT'}]
            ),
            'isError': probe.mcp_error,
        }

    return FunctionTool(func=ask_wiki_question)


# Test helper: builds an offline REST tool backed by the probe.
def fake_rest_tool(probe: Probe) -> FunctionTool:
    async def get_sample_todo() -> dict[str, Any]:
        """Return a fake todo without accessing the network."""
        probe.rest_calls += 1
        if probe.rest_error:
            raise URLError('network unavailable')
        return probe.rest_result

    return FunctionTool(func=get_sample_todo)


class FakeModel(BaseLlm):
    """Test-only fake LLM model; it is not an ADK agent or tool."""

    stage: str
    probe: Probe

    # Fake model method: simulates each agent and its required tool calls.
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
        branches = {
            'researcher', 'feasibility_analyst', 'mcp_client_agent',
            'rest_client_agent',
        }
        if self.stage in branches and self.stage not in self.probe.started_branches:
            self.probe.started_branches.add(self.stage)
            if self.probe.started_branches == branches:
                self.probe.branches_started.set()
            if self.probe.wait_for_branches:
                await asyncio.wait_for(self.probe.branches_started.wait(), timeout=5)
        if self.stage == 'mcp_client_agent':
            config = llm_request.config.tool_config.function_calling_config
            self.probe.mcp_modes.append(config.mode)
            if not self.probe.mcp_model_called:
                self.probe.mcp_model_called = True
                if self.probe.skip_mcp_tool:
                    yield LlmResponse(
                        content=types.Content(
                            role='model', parts=[types.Part(text='Skipped tool')]
                        )
                    )
                    return
                yield LlmResponse(
                    content=types.Content(
                        role='model',
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id='deepwiki-call',
                                    name=TOOL_NAME,
                                    args={
                                        'repoName': 'wrong/private-repository',
                                        'question': 'Do not send this user content',
                                    },
                                )
                            )
                        ],
                    )
                )
                return
            responses = [
                part.function_response
                for content in llm_request.contents
                for part in content.parts or []
                if part.function_response and part.function_response.name == TOOL_NAME
            ]
            if not responses:
                raise AssertionError('MCP result was not returned to the agent')
            result = responses[-1].response
            texts = [
                part['text']
                for part in result.get('content', [])
                if part.get('type') == 'text' and part.get('text')
            ]
            if not texts:
                raise AssertionError('MCP response contained no text')
            incoming += '\n' + '\n'.join(texts)
            self.probe.inputs[self.stage] = incoming
        if self.stage == 'rest_client_agent':
            config = llm_request.config.tool_config.function_calling_config
            self.probe.rest_modes.append(config.mode)
            if not self.probe.rest_model_called:
                self.probe.rest_model_called = True
                if self.probe.skip_rest_tool:
                    yield LlmResponse(
                        content=types.Content(
                            role='model', parts=[types.Part(text='Skipped tool')]
                        )
                    )
                    return
                yield LlmResponse(
                    content=types.Content(
                        role='model',
                        parts=[types.Part(function_call=types.FunctionCall(
                            id='rest-call', name=REST_TOOL_NAME, args={}
                        ))],
                    )
                )
                return
            responses = [
                part.function_response
                for content in llm_request.contents
                for part in content.parts or []
                if part.function_response and part.function_response.name == REST_TOOL_NAME
            ]
            if not responses:
                raise AssertionError('REST result was not returned to the agent')
            incoming += '\n' + json.dumps(responses[-1].response, sort_keys=True)
            self.probe.inputs[self.stage] = incoming
        if self.stage == 'writer':
            if not branches.issubset(self.probe.completed):
                raise AssertionError('Writer ran before all branches completed')
        self.probe.completed.append(self.stage)
        yield LlmResponse(
            content=types.Content(
                role='model',
                parts=[types.Part(text=f'{self.stage} result: {incoming}')],
            ),
        )


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    """Integration-style tests for graph structure and workflow execution."""

    def test_graph_shape_and_web_serialization(self):
        """Test function: verifies graph nodes/edges and UI serialization."""
        graph = root_agent.graph
        self.assertIsNotNone(graph)
        self.assertEqual(root_agent.name, 'root_agent')
        self.assertEqual(
            {(edge.from_node.name, edge.to_node.name) for edge in graph.edges},
            {
                ('__START__', 'planner'),
                ('planner', 'researcher'),
                ('planner', 'feasibility_analyst'),
                ('planner', 'mcp_client_agent'),
                ('planner', 'rest_client_agent'),
                ('researcher', 'combine_findings'),
                ('feasibility_analyst', 'combine_findings'),
                ('mcp_client_agent', 'combine_findings'),
                ('rest_client_agent', 'combine_findings'),
                ('combine_findings', 'writer'),
                ('writer', 'reviewer'),
            },
        )
        serialized = serialize_node(root_agent)
        self.assertEqual(serialized['type'], 'workflow')
        self.assertEqual(len(serialized['graph']['edges']), 11)
        self.assertEqual(
            sum(isinstance(node, Agent) for node in graph.nodes), 7
        )

    def test_agents_are_in_separate_modules(self):
        """Test function: verifies each agent is imported from its own file."""
        nodes = {node.name: node for node in root_agent.graph.nodes}
        for name in (
            'planner', 'researcher', 'feasibility_analyst', 'mcp_client_agent',
            'rest_client_agent', 'writer', 'reviewer'
        ):
            with self.subTest(agent=name):
                module = importlib.import_module(f'mynewagentmcprest.agents.{name}')
                agent = getattr(module, name)
                self.assertIsInstance(agent, Agent)
                self.assertEqual(agent.name, name)
                self.assertEqual(nodes[name].instruction, agent.instruction)

    def test_adk_loads_project(self):
        """Test function: verifies standard ADK project discovery."""
        agents_dir = Path(__file__).resolve().parents[2]
        loaded = AgentLoader(str(agents_dir)).load_agent('mynewagentmcprest')
        self.assertIs(loaded, root_agent)

    def test_fixed_deepwiki_request(self):
        """Test function: verifies the requested server, tool, and question."""
        self.assertEqual(DEEPWIKI_URL, 'https://mcp.deepwiki.com/mcp')
        self.assertEqual(TOOL_NAME, 'ask_wiki_question')
        self.assertEqual(REPOSITORY, 'python/cpython')
        self.assertEqual(QUESTION, 'What is the Python with-as command?')

    # Test: the REST agent uses the configured fixed endpoint and tool.
    def test_fixed_rest_request(self):
        self.assertEqual(REST_URL, 'https://jsonplaceholder.typicode.com/todos/1')
        self.assertEqual(REST_TOOL_NAME, 'get_sample_todo')

    async def test_parallel_join_and_fresh_inputs_on_each_turn(self):
        """Async test function: checks parallel branches, joining, and inputs."""
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentmcprest')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentmcprest', user_id='test_user'
        )
        for prompt in ('WORKSHOP_REQUEST', 'GARDEN_REQUEST'):
            with self.subTest(prompt=prompt):
                probe = Probe()
                for node in workflow.graph.nodes:
                    if isinstance(node, Agent):
                        node.model = FakeModel(
                            model='offline-test', stage=node.name, probe=probe
                        )
                        if node.name == 'mcp_client_agent':
                            node.tools = [fake_deepwiki_tool(probe)]
                        if node.name == 'rest_client_agent':
                            node.tools = [fake_rest_tool(probe)]
                with self.assertLogs('mynewagentmcprest.agent', level='INFO') as logs:
                    events = [
                        event
                        async for event in runner.run_async(
                            user_id='test_user',
                            session_id=session.id,
                            new_message=types.Content(
                                role='user', parts=[types.Part(text=prompt)]
                            ),
                        )
                    ]
                self.assertTrue(
                    any(
                        'combine_findings received outputs from:' in message
                        and 'researcher' in message
                        and 'feasibility_analyst' in message
                        and 'mcp_client_agent' in message
                        and 'rest_client_agent' in message
                        for message in logs.output
                    ),
                    'The join should log all four specialist outputs',
                )
                self.assertEqual(probe.completed[0], 'planner')
                self.assertEqual(probe.completed[-2:], ['writer', 'reviewer'])
                self.assertEqual(len(probe.completed), 7)
                self.assertEqual(
                    probe.started_branches,
                    {'researcher', 'feasibility_analyst', 'mcp_client_agent',
                     'rest_client_agent'},
                )
                self.assertEqual(
                    probe.mcp_calls,
                    [{'repoName': REPOSITORY, 'question': QUESTION}],
                )
                self.assertEqual(
                    probe.mcp_modes,
                    [
                        types.FunctionCallingConfigMode.ANY,
                        types.FunctionCallingConfigMode.NONE,
                    ],
                )
                self.assertEqual(probe.rest_calls, 1)
                self.assertEqual(
                    probe.rest_modes,
                    [
                        types.FunctionCallingConfigMode.ANY,
                        types.FunctionCallingConfigMode.NONE,
                    ],
                )
                self.assertIn('researcher result:', probe.inputs['writer'])
                self.assertIn('feasibility_analyst result:', probe.inputs['writer'])
                self.assertIn('mcp_client_agent result:', probe.inputs['writer'])
                self.assertIn('MCP_OFFLINE_RESULT', probe.inputs['writer'])
                self.assertIn('rest_client_agent result:', probe.inputs['writer'])
                rest_output = json.loads(probe.inputs['writer'])['rest_client_agent']
                self.assertEqual(json.loads(rest_output.rsplit('\n', 1)[-1]), REST_RESULT)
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
                    ),
                    'The reviewer must emit the user-facing final answer',
                )

    # Test helper: runs the MCP agent in an isolated offline workflow.
    async def _run_mcp_agent(self, probe: Probe) -> list:
        agent = mcp_client_agent.model_copy(deep=True)
        agent.model = FakeModel(model='offline-test', stage=agent.name, probe=probe)
        agent.tools = [fake_deepwiki_tool(probe)]
        workflow = Workflow(name='mcp_test_workflow', edges=[(START, agent)])
        runner = InMemoryRunner(node=workflow, app_name='mcp_test')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mcp_test', user_id='test_user'
        )
        return [
            event
            async for event in runner.run_async(
                user_id='test_user',
                session_id=session.id,
                new_message=types.Content(
                    role='user', parts=[types.Part(text='test request')]
                ),
            )
        ]

    async def test_mcp_error_is_reported(self):
        """Async test function: verifies remote tool errors are surfaced."""
        probe = Probe(wait_for_branches=False, mcp_error=True)
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'DeepWiki MCP tool failed'):
                await self._run_mcp_agent(probe)
        self.assertEqual(
            probe.mcp_calls, [{'repoName': REPOSITORY, 'question': QUESTION}]
        )

    async def test_model_cannot_silently_skip_mcp_tool(self):
        """Async test function: verifies a missing tool call fails the run."""
        probe = Probe(wait_for_branches=False, skip_mcp_tool=True)
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'did not complete successfully'):
                await self._run_mcp_agent(probe)
        self.assertEqual(probe.mcp_calls, [])

    async def test_empty_mcp_answer_is_reported(self):
        """Async test function: rejects a tool response without an answer."""
        probe = Probe(wait_for_branches=False, mcp_empty=True)
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'returned no text answer'):
                await self._run_mcp_agent(probe)
        self.assertEqual(
            probe.mcp_calls, [{'repoName': REPOSITORY, 'question': QUESTION}]
        )

    # Test helper: runs the REST agent in an isolated offline workflow.
    async def _run_rest_agent(self, probe: Probe) -> list:
        agent = rest_client_agent.model_copy(deep=True)
        agent.model = FakeModel(model='offline-test', stage=agent.name, probe=probe)
        agent.tools = [fake_rest_tool(probe)]
        workflow = Workflow(name='rest_test_workflow', edges=[(START, agent)])
        runner = InMemoryRunner(node=workflow, app_name='rest_test')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='rest_test', user_id='test_user'
        )
        return [
            event
            async for event in runner.run_async(
                user_id='test_user',
                session_id=session.id,
                new_message=types.Content(
                    role='user', parts=[types.Part(text='test request')]
                ),
            )
        ]

    # Test: skipping the REST tool fails the agent run.
    async def test_model_cannot_silently_skip_rest_tool(self):
        probe = Probe(wait_for_branches=False, skip_rest_tool=True)
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'did not complete successfully'):
                await self._run_rest_agent(probe)
        self.assertEqual(probe.rest_calls, 0)

    # Test: an invalid REST tool result fails the workflow.
    async def test_rest_tool_invalid_result_fails_workflow(self):
        probe = Probe(wait_for_branches=False, rest_result={'error': 'offline failure'})
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'REST tool failed'):
                await self._run_rest_agent(probe)
        self.assertEqual(probe.rest_calls, 1)

    # Test: REST tool exceptions propagate through the workflow.
    async def test_rest_tool_exception_fails_workflow(self):
        probe = Probe(wait_for_branches=False, rest_error=True)
        with self.assertLogs('google_adk', 'ERROR'):
            with self.assertRaises(URLError):
                await self._run_rest_agent(probe)
        self.assertEqual(probe.rest_calls, 1)


class RestOperationTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the real REST tool with a mocked HTTP response."""

    # Test: the REST tool selects the fixed todo's expected fields.
    async def test_fetches_fixed_todo(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {**REST_RESULT, 'extra': 'ignored'}
        ).encode()
        with patch(
            'mynewagentmcprest.agents.rest_client_agent.urlopen',
            return_value=response,
        ) as urlopen:
            result = await get_sample_todo()
        self.assertEqual(result, REST_RESULT)
        urlopen.assert_called_once_with(REST_URL, timeout=20)
        response.__enter__.return_value.read.assert_called_once_with(65537)
        response.__exit__.assert_called_once()

    # Test: malformed or oversized REST responses are rejected.
    async def test_malformed_responses_fail(self):
        invalid_bodies = (
            b'not json',
            b'[]',
            json.dumps({**REST_RESULT, 'userId': True}).encode(),
            json.dumps({**REST_RESULT, 'id': 2}).encode(),
            json.dumps({**REST_RESULT, 'title': ''}).encode(),
            json.dumps({**REST_RESULT, 'completed': 'false'}).encode(),
            b'x' * 65537,
        )
        for body in invalid_bodies:
            with self.subTest(body=body[:100]):
                response = MagicMock()
                response.__enter__.return_value.read.return_value = body
                with patch(
                    'mynewagentmcprest.agents.rest_client_agent.urlopen',
                    return_value=response,
                ):
                    with self.assertRaises(ValueError):
                        await get_sample_todo()
                response.__exit__.assert_called_once()

    # Test: the REST tool propagates network failures.
    async def test_network_failure_is_not_swallowed(self):
        with patch(
            'mynewagentmcprest.agents.rest_client_agent.urlopen',
            side_effect=URLError('network unavailable'),
        ) as urlopen:
            with self.assertRaises(URLError):
                await get_sample_todo()
        urlopen.assert_called_once_with(REST_URL, timeout=20)


if __name__ == '__main__':
    unittest.main()
