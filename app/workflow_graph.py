from langgraph.graph import StateGraph, START, END
from app.decision_node import decision_node
from app.rag_node import rag_node
from app.weather import weather_node

def route_after_decision(state):
    if state.get("route") == "weather":
        return "weather_node"
    else:
        return "rag_node"

def get_workflow():
    graph = StateGraph(dict)
    graph.add_node("decision_node", decision_node)
    graph.add_node("weather_node", weather_node)
    graph.add_node("rag_node", rag_node)
    graph.add_edge(START, "decision_node")
    graph.add_conditional_edges(
        "decision_node",
        route_after_decision,
        {
            "weather_node": "weather_node",
            "rag_node": "rag_node"
        }
    )
    graph.add_edge("weather_node", END)
    graph.add_edge("rag_node", END)
    return graph.compile()
