"""Feasibility analyst agent for the workflow graph."""

from google.adk.agents.llm_agent import Agent

from ..config import MODEL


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
