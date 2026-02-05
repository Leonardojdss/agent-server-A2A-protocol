from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import operator
import os
import logging

logger = logging.getLogger(__name__)

# Define the state of the graph
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    research_data: str

# Node 1: Research Node
# In a real scenario, this would call a Search API (Tavily, Google, etc).
# Here we simulate research using the LLM itself to "hallucinate" accurate info or retrieve internal knowledge.
async def research_node(state: AgentState):
    logger.info("--- RESEARCHING ---")
    messages = state['messages']
    last_message = messages[-1]
    query = last_message.content
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Prompt to simulate gathering information
    prompt = [
        SystemMessage(content="You are a research assistant. Your goal is to gather detailed information about the user's query. "
                              "Provide a comprehensive summary of facts, key points, and relevant details about the topic. "
                              "Act as if you had access to a search engine and are summarizing the findings."),
        HumanMessage(content=f"Research topic: {query}")
    ]
    
    response = await llm.ainvoke(prompt)
    return {"research_data": response.content}

# Node 2: Answer Node
# Synthesizes the research data into a final answer
async def answer_node(state: AgentState):
    logger.info("--- WRITING ANSWER ---")
    research_content = state['research_data']
    original_query = state['messages'][0].content
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = [
        SystemMessage(content="You are a professional writer. Using the provided research data, write a clear, concise, and well-structured response to the user's original query."),
        HumanMessage(content=f"Original Query: {original_query}\n\nResearch Data:\n{research_content}")
    ]
    
    response = await llm.ainvoke(prompt)
    return {"messages": [response]}
