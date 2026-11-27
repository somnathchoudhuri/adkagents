from google.adk.agents.llm_agent import Agent

# ADK agent: answers user questions as the project's root agent.
root_agent = Agent(
    model='gemini-3.8-flash',
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction='Answer user questions to the best of your knowledge',
)
