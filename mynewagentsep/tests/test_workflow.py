import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
import importlib
from pathlib import Path
import unittest

from google.adk.agents.llm_agent import Agent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.cli.utils.graph_serialization import serialize_node
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from mynewagentsep.agent import root_agent


@dataclass
class Probe:
    """Test-only data container for observing fake-model execution."""

    inputs: dict[str, str] = field(default_factory=dict)
    completed: list[str] = field(default_factory=list)
    started_branches: set[str] = field(default_factory=set)
    both_started: asyncio.Event = field(default_factory=asyncio.Event)


class FakeModel(BaseLlm):
    """Test-only fake LLM model; it is not an ADK agent or tool."""

    stage: str
    probe: Probe

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        # Fake-model method: record inputs and yield deterministic output.
        incoming = '\n'.join(
            part.text
            for content in llm_request.contents
            for part in content.parts or []
            if part.text
        )
        self.probe.inputs[self.stage] = incoming
        if self.stage in {'researcher', 'feasibility_analyst'}:
            self.probe.started_branches.add(self.stage)
            if len(self.probe.started_branches) == 2:
                self.probe.both_started.set()
            await asyncio.wait_for(self.probe.both_started.wait(), timeout=5)
        if self.stage == 'writer':
            if not {'researcher', 'feasibility_analyst'}.issubset(
                self.probe.completed
            ):
                raise AssertionError('Writer ran before both branches completed')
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
                ('researcher', 'combine_findings'),
                ('feasibility_analyst', 'combine_findings'),
                ('combine_findings', 'writer'),
                ('writer', 'reviewer'),
            },
        )
        serialized = serialize_node(root_agent)
        self.assertEqual(serialized['type'], 'workflow')
        self.assertEqual(len(serialized['graph']['edges']), 7)
        self.assertEqual(
            sum(isinstance(node, Agent) for node in graph.nodes), 5
        )

    def test_agents_are_in_separate_modules(self):
        """Test function: verifies each agent is imported from its own file."""
        nodes = {node.name: node for node in root_agent.graph.nodes}
        for name in (
            'planner', 'researcher', 'feasibility_analyst', 'writer', 'reviewer'
        ):
            with self.subTest(agent=name):
                module = importlib.import_module(f'mynewagentsep.agents.{name}')
                agent = getattr(module, name)
                self.assertIsInstance(agent, Agent)
                self.assertEqual(agent.name, name)
                self.assertEqual(nodes[name].instruction, agent.instruction)

    def test_adk_loads_project(self):
        """Test function: verifies standard ADK project discovery."""
        agents_dir = Path(__file__).resolve().parents[2]
        loaded = AgentLoader(str(agents_dir)).load_agent('mynewagentsep')
        self.assertIs(loaded, root_agent)

    async def test_parallel_join_and_fresh_inputs_on_each_turn(self):
        """Async test function: checks parallel branches, joining, and inputs."""
        workflow = root_agent.model_copy(deep=True)
        runner = InMemoryRunner(node=workflow, app_name='mynewagentsep')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='mynewagentsep', user_id='test_user'
        )
        for prompt in ('WORKSHOP_REQUEST', 'GARDEN_REQUEST'):
            with self.subTest(prompt=prompt):
                probe = Probe()
                for node in workflow.graph.nodes:
                    if isinstance(node, Agent):
                        node.model = FakeModel(
                            model='offline-test', stage=node.name, probe=probe
                        )
                with self.assertLogs('mynewagentsep.agent', level='INFO') as logs:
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
                        for message in logs.output
                    ),
                    'The join should log both specialist outputs',
                )
                self.assertEqual(probe.completed[0], 'planner')
                self.assertEqual(probe.completed[-2:], ['writer', 'reviewer'])
                self.assertEqual(len(probe.completed), 5)
                self.assertEqual(
                    probe.started_branches, {'researcher', 'feasibility_analyst'}
                )
                self.assertIn('researcher result:', probe.inputs['writer'])
                self.assertIn('feasibility_analyst result:', probe.inputs['writer'])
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


if __name__ == '__main__':
    unittest.main()
