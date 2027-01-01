# entry point: builds LangGraph graph, runs it
import json
import pandas as pd
from langgraph.graph import StateGraph, END
from agents.state import AgentState
from agents.forecast_agent import forecast_agent
from agents.alert_agent import alert_agent
from agents.report_agent import report_agent
from agents.drift_agent import drift_agent

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_agent)
    graph.add_node("alert", alert_agent)
    graph.add_node("report", report_agent)
    graph.add_node("drift", drift_agent)

    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "drift")
    graph.add_edge("drift", "report")
    graph.add_edge("report", END)

    return graph.compile()

if __name__ == "__main__":
    app = build_graph()
    initial_state = {
        "run_id": pd.Timestamp.now(tz="UTC").isoformat(),
        "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    result = app.invoke(initial_state)
    print(json.dumps(result, indent=2, default=str))