"""Researcher agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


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
