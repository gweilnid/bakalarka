from google.adk.agents import Agent
from google.adk.tools import google_search


def create_researcher_agent() -> Agent:
    return Agent(
        name="researcher",
        model="gemini-2.5-flash",
        instruction=(
            "You are a research assistant. Given a specific research question, "
            "use Google Search to find relevant, up-to-date information. "
            "Return a structured answer with: "
            "1. A concise answer to the question "
            "2. Key facts and data points "
            "3. Source URLs for each piece of information "
            "Format your response as JSON with fields: answer, sources (list of {url, title, snippet})"
        ),
        description="A research agent that searches the web for information on a given topic.",
        tools=[google_search],
    )
