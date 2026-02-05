from langgraph.graph import StateGraph, END
from .nodes import AgentState, research_node, answer_node

def create_graph():
    # Initialize the graph with the AgentState
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("research", research_node)
    workflow.add_node("answer", answer_node)

    # Define edges
    # Standard flow: Start -> research -> answer -> End
    workflow.set_entry_point("research")
    workflow.add_edge("research", "answer")
    workflow.add_edge("answer", END)

    # Compile the graph
    app = workflow.compile()
    return app
