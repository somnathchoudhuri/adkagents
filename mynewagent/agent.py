"""A native ADK workflow with parallel branches and an explicit join."""

from collections.abc import AsyncGenerator
import logging
from typing import Any

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import Agent
from google.adk.events.event import Event
from google.adk.workflow import START, JoinNode, Workflow

logger = logging.getLogger(__name__)

MODEL = 'gemini-3.8-flash'


class LoggingJoinNode(JoinNode):
    """Joins predecessor outputs and logs which branches arrived."""

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
        # Join-node implementation: log arrivals and emit their combined outputs.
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


# LLM agent: creates the brief that starts the workflow.
planner = Agent(
    model=MODEL,
    name='planner',
    mode='single_turn',
    description='Turns the user request into a self-contained brief.',
    instruction=(
        'Create a concise brief for the incoming user request. Include the '
        'original request, goal, constraints, assumptions, and questions to '
        'investigate. Preserve all details needed by downstream agents, which '
        'will receive your brief rather than the original conversation. '
        'If details are missing, label reasonable assumptions explicitly.'
    ),
)

# LLM agent: researches ideas and background for one workflow branch.
researcher = Agent(
    model=MODEL,
    name='researcher',
    mode='single_turn',
    description='Develops ideas and relevant background from the brief.',
    instruction=(
        'Given the brief, develop useful options, background, and tradeoffs '
        'from your existing knowledge. You have no web browsing tools: do not '
        'claim live research or invent sources. Label uncertainty. Return '
        'the original brief followed by your findings so the writer retains '
        'the user request and constraints.'
    ),
)

# LLM agent: assesses feasibility in parallel with the researcher.
feasibility_analyst = Agent(
    model=MODEL,
    name='feasibility_analyst',
    mode='single_turn',
    description='Independently assesses practicality, risks, and next steps.',
    instruction=(
        'Given the brief, assess feasibility, dependencies, risks, effort, '
        'and practical next steps. Do not invent precise costs or timelines. '
        'Label estimates and assumptions. Return the original brief followed '
        'by your assessment so the writer retains the user constraints.'
    ),
)

# Workflow join node: waits for both specialist agents and combines outputs.
combine_findings = LoggingJoinNode(
    name='combine_findings',
    description='Waits for both parallel specialists and combines their outputs.',
)

# LLM agent: synthesizes the joined specialist outputs into a draft.
writer = Agent(
    model=MODEL,
    name='writer',
    mode='single_turn',
    description='Synthesizes both specialist outputs into a useful draft.',
    instruction=(
        'Your input contains outputs keyed by researcher and '
        'feasibility_analyst. Use BOTH outputs to draft a clear answer to the '
        'original request. Reconcile conflicting recommendations, respect '
        'constraints, and preserve uncertainty. Include a short request and '
        'constraints summary followed by the draft for the reviewer.'
    ),
)

# LLM agent: reviews the draft and returns the final user-facing answer.
reviewer = Agent(
    model=MODEL,
    name='reviewer',
    mode='single_turn',
    description='Checks and improves the draft, then delivers the final answer.',
    instruction=(
        'Review the incoming draft against its request and constraints '
        'summary. Correct inconsistencies, remove unsupported claims, and '
        'improve clarity and practicality. Return the polished final answer '
        'directly to the user, not review notes or an approval message. '
        'Keep relevant caveats and explicitly state unresolved uncertainty.'
    ),
)

# Graph workflow: defines the start, parallel fan-out, join, and final chain.
root_agent = Workflow(
    name='root_agent',
    description='Plans, investigates in parallel, synthesizes, and reviews.',
    edges=[
        (START, planner),
        (planner, (researcher, feasibility_analyst)),
        ((researcher, feasibility_analyst), combine_findings),
        (combine_findings, writer, reviewer),
    ],
)
