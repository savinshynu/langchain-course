from typing import List
from pydantic import BaseModel, Field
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
from langchain.agents.structured_output import ToolStrategy # Rather than outputing a raw text, we can define the formats of the final output into dataclasses, pydantic objects or json  for downstream applications.

# Whole Tavily custom function can be replaced by the TavilySearch tool
#from tavily import TavilyClient

# Define Pydantic classes
class Source(BaseModel):
    """Schema for describing the source""" 
    url: str = Field(description="The Url of the source")

class AgentResponse(BaseModel):
    """Schema for the response from the agent"""
    answer: str = Field(description="The response of the agent to a query")
    sources: List[Source] = Field(default_factory=list, description="List of source used to generate the answer") # default factory is used to populate the response with empty list if no answer

#tav = TavilyClient() #Instantiating a Tavily Client with the Tavily API key
#@tool
#def search(query: str) -> str:
    """
    Tool that searches the web and return the results
    Args:
        query: input query
    Returns:
        Results from the query

    """
#    print(f"Searching for {query} in database")
#    return tav.search(query=query)

# reasoning engine
llm = ChatOllama(
        model="qwen2.5:7b",
        temperature=0
    )

# list of tools needed
#tools = [search]
tools = [TavilySearch()]

# Now create an agent here
# We can create agents in a way that they output answers in a structured manner which can be used for
# downstream applications such as the json or the pydantic object format. Otherwise would need text parsing
# ProviderStratey: will use the native model strategy (openai, claude proprietary models)
# ToolStrategy: Custom strategy
agent = create_agent(model=llm, tools=tools, response_format=ToolStrategy(AgentResponse))

def main():
    
    result = agent.invoke(
        {
            "messages": [HumanMessage(
                content="search for 3 job postings for an ai engineer containing langchain and langgraph requirements in Germany on linkedin and list their details. Collect the post from last week"
            )]
        }
    )
    structured = result.get("structured_response")
    if structured is None:
        print("No structured response. Keys:", result.keys())
    else:
        print(structured.answer)
        for source in structured.sources:
            print(source.url)

if __name__ == "__main__":
    main()