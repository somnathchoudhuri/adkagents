"""Writer agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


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
