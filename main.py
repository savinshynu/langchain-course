from dotenv import load_dotenv

load_dotenv()

# Agents need both LLM reasoning and tools
from langchain.agents import create_agent
from langchain.tools import tool # tool decorator: these are functions that agents can execute
# Define a function on what to do along with a tool decorator
# Tools are callable functions with well define input and output that will be passed onto an LLM Model
# Model decides to invoke a model based on the LLM input
from langchain_ollama import ChatOllama # LLM call
from langchain_core.messages import HumanMessage # input to the LLM
from langchain_tavily import TavilySearch # Websearch tool for AI agents

# Whole Tavily custom function can be replaced by the TavilySearch tool
from tavily import TavilyClient

tav = TavilyClient() #Instantiating a Tavily Client with the Tavily API key


@tool
def search(query: str) -> str:
    """
    Tool that searches the web and return the results
    Args:
        query: input query
    Returns:
        Results from the query

    """
    print(f"Searching for {query} in database")
    return tav.search(query=query)



def main():
    #search("hello world")
    
    # our reasoning engine
    llm = ChatOllama(
        model="llama3.2:latest",
        temperature=0
    )

    # list of tools needed
    #tools = [search]
    tools = [TavilySearch()]

    # Now create an agent here
    agent = create_agent(model=llm, tools=tools)

    # Now we call the agent
    result = agent.invoke({"messages": HumanMessage(content="What are the major difference between data scientists and AI engineers? Should data scientists learn AI engineering skills?")})
if __name__ == "__main__":
    main()