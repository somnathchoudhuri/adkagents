"""Planner agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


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
