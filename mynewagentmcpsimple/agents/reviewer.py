"""Reviewer agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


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
