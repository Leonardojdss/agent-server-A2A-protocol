from langchain_core.messages import HumanMessage
from .workflow.graph import create_graph

class ResearchWebAgent:
    """
    Class ResearchWebAgent that implements web research capabilities using LangGraph.
    """
    
    def __init__(self):
        self.graph = create_graph()

    async def invoke(self, input_text: str | None = None) -> str:
        if not input_text:
            return "Nenhum tópico de pesquisa fornecido."
            
        inputs = {"messages": [HumanMessage(content=input_text)]}
        
        # Invoke the graph
        # Since the graph returns the final state, we extract the last message
        result = await self.graph.ainvoke(inputs) # type: ignore
        
        # Extract the final answer from the messages history
        last_message = result['messages'][-1]
        return last_message.content
