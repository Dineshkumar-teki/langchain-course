from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

load_dotenv()
# tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool searches over the internet
    param:
        query: The query to search over
    return:
        The search result
    """
    print(f"searching {query}")
    return tavily.search(query=query)

llm = ChatOpenAI(model="gpt-4o-mini")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    response = agent.invoke({"messages": HumanMessage(content="Search for 3 active jobs on linkedin for AI Engineering role with active skills like langchain, langsmith, agents, automations. the response should be role summary in one line and redirect link(from where should you have taken)")})
    print(response)

if __name__ == "__main__":
    main()
