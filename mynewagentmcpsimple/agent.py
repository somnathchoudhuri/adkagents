"""A native ADK workflow with parallel branches and an explicit join."""

from collections.abc import AsyncGenerator
import logging
from typing import Any

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.workflow import START, JoinNode, Workflow

from .agents.feasibility_analyst import feasibility_analyst
from .agents.planner import planner
from .agents.researcher import researcher
from .agents.reviewer import reviewer
from .agents.writer import writer
from .config import MODEL as MODEL
from .nodes.mcp_client import mcp_client


logger = logging.getLogger(__name__)


class LoggingJoinNode(JoinNode):
    """Joins predecessor outputs and logs which branches arrived."""

    # Workflow node implementation: logs arrivals and forwards the joined outputs.
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
        sources = (
            ', '.join(node_input)
            if isinstance(node_input, dict)
            else type(node_input).__name__
        )
        logger.info('%s received outputs from: %s', self.name, sources)
        yield Event(
            output=node_input,
            branch=ctx._invocation_context.branch,
        )


# Workflow join node: waits for the two agents and the MCP function.
combine_findings = LoggingJoinNode(
    name='combine_findings',
    description='Waits for both specialists and the MCP lookup.',
)

# Graph workflow: ADK wraps the Python MCP function as a non-LLM FunctionNode.
root_agent = Workflow(
    name='root_agent',
    description='Plans, investigates in parallel including DeepWiki, and reviews.',
    edges=[
        (START, planner),
        (planner, (researcher, feasibility_analyst, mcp_client)),
        ((researcher, feasibility_analyst, mcp_client), combine_findings),
        (combine_findings, writer, reviewer),
    ],
)
