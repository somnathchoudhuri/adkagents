"""Writer agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


# LLM agent: synthesizes the joined specialist outputs into a draft.
writer = Agent(
    model=MODEL,
    name='writer',
    mode='single_turn',
    description='Synthesizes specialist, MCP, and REST findings into a useful draft.',
    instruction=(
        'Your input contains outputs keyed by researcher, '
        'feasibility_analyst, mcp_client_agent, and rest_client_agent. Use the researcher and '
        'feasibility outputs to draft a clear answer to the original request. '
        'Use and attribute the DeepWiki findings when they are relevant; '
        'otherwise do not add unrelated Python details. The REST result is a '
        'sample todo, not user data; mention it only when relevant. Reconcile conflicting '
        'recommendations, respect constraints, and preserve uncertainty. '
        'Include a short request and constraints summary followed by the '
        'draft for the reviewer.'
    ),
)
