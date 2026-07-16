"""
Graph construction for the Stock Analysis Agent.

Architecture
------------

    START
      |
      v
  validate_input ----(error)----> error_handler --> END
      |(ok)
      v
   fetch_data ----------(error)----> error_handler --> END
      |(ok)
      v
 calculate_indicators --(error)----> error_handler --> END
      |(ok)
      v
 generate_recommendation
      |
      v
   format_report
      |
      v
     END

Every "business logic" node can fail without raising -- it sets
state["status"] = "error" and state["error"] / state["error_stage"].
A conditional edge after each of the first three nodes checks state["status"]
and routes to a single shared error_handler node if anything went wrong,
so failure handling logic lives in exactly one place.
"""

from langgraph.graph import StateGraph, END

from .state import AgentState
from .nodes import (
    validate_input_node,
    fetch_data_node,
    calculate_indicators_node,
    generate_recommendation_node,
    format_report_node,
    error_handler_node,
)


def _route_on_status(state: AgentState) -> str:
    """Shared conditional-edge function: go to error handler on failure."""
    return "error" if state.get("status") == "error" else "continue"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("validate_input", validate_input_node)
    graph.add_node("fetch_data", fetch_data_node)
    graph.add_node("calculate_indicators", calculate_indicators_node)
    graph.add_node("generate_recommendation", generate_recommendation_node)
    graph.add_node("format_report", format_report_node)
    graph.add_node("error_handler", error_handler_node)

    graph.set_entry_point("validate_input")

    graph.add_conditional_edges(
        "validate_input", _route_on_status, {"continue": "fetch_data", "error": "error_handler"}
    )
    graph.add_conditional_edges(
        "fetch_data", _route_on_status,
        {"continue": "calculate_indicators", "error": "error_handler"}
    )
    graph.add_conditional_edges(
        "calculate_indicators", _route_on_status,
        {"continue": "generate_recommendation", "error": "error_handler"}
    )

    # These two are not expected to fail in ways that need re-routing,
    # but generate_recommendation still sets status/error defensively.
    graph.add_edge("generate_recommendation", "format_report")
    graph.add_edge("format_report", END)
    graph.add_edge("error_handler", END)

    return graph.compile()


def analyze_stock(ticker: str, period_days: int = 60) -> AgentState:
    """Convenience entry point: run the compiled graph for a single ticker."""
    app = build_graph()
    initial_state: AgentState = {
        "ticker": ticker,
        "period_days": period_days,
        "status": "pending",
    }
    final_state = app.invoke(initial_state)
    return final_state
