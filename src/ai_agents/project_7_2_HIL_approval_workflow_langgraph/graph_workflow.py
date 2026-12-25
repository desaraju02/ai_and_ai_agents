from typing import TypedDict

from prompts import build_risk_analysis_prompt
from llm_service import call_llm
from langgraph.graph import StateGraph, START, END


class ApprovalState(TypedDict):
    request_text: str
    risk_level: str
    risk_reason: str
    recommended_action: str
    human_decision: str
    final_result: str
    
    
def parse_risk_output(ai_text: str) -> dict:
    parsed = {
        "risk_level": "Medium",
        "risk_reason": "Could not confidently determine the risk level.",
        "recommended_action": "Human Review"
    }
    lines = ai_text.splitlines()
    for line in lines:
        if line.lower().strip().startswith("risk level:"):
            parsed["risk_level"] = line.split(":", 1)[1].strip()
        elif line.lower().strip().startswith("risk reason:"):
            parsed["risk_reason"] = line.split(":", 1)[1].strip()
        elif line.lower().strip().startswith("recommended action:"):
            parsed["recommended_action"] = line.split(":", 1)[1].strip()
    return parsed

def risk_analysis_node(state: ApprovalState) -> dict[str, str]:
    prompt = build_risk_analysis_prompt(state["request_text"])
    system_prompt = "You are an enterprise risk analysis assistant. Analyze the following business request."
    ai_output = call_llm(system_prompt, prompt)
    parsed = parse_risk_output(ai_output)
    return {"risk_level": parsed["risk_level"], "risk_reason": parsed["risk_reason"], "recommended_action": parsed["recommended_action"]}

def human_review_node(state: ApprovalState) -> dict[str, str]:
    final_result = f"""Business Request: {state["request_text"]}
    Risk Level: {state["risk_level"]}
    Risk Reason: {state["risk_reason"]}
    Recommended Action: {state["recommended_action"]}
    Status: Waiting for Human Review
    Explanation: The risk level is Medium / High. Choose Approva or Reject.
    """
    return {"final_result": final_result}


def auto_approve_node(state: ApprovalState) -> dict[str, str]:
    final_result = f"""Business Request: {state["request_text"]}
    Risk Level: {state["risk_level"]}
    Risk Reason: {state["risk_reason"]}
    Recommended Action: {state["recommended_action"]}
    Human Decision: {state["human_decision"]}
    Final Decsion: Auto Approved
    Explanation: The risk level is low and the recommended action is to auto-approve.
    """
    return {"final_result": final_result}

def final_decision_node(state: ApprovalState) -> dict:
    # Read human decision from state.
    decision = state["human_decision"]

    # Create final result after human decision.
    final_result = f"""
# Final Approval Decision

## Request
{state["request_text"]}

## Risk Level
{state["risk_level"]}

## Risk Reason
{state["risk_reason"]}

## Human Decision
{decision}

## Final Result
The request has been {decision.lower()} by the human reviewer.
"""

    return {
        "final_result": final_result
    }


def route_after_risk_analysis(state: ApprovalState) -> str:
    # Conditional routing based on AI risk level.

    risk = state["risk_level"].lower()

    # Low-risk requests can be auto-approved.
    if risk == "low":
        return "auto_approve"

    # Medium and high-risk requests require human review.
    return "human_review"


def build_initial_approval_graph():
    # Create graph for first phase:
    # risk analysis → auto approve OR human review.
    workflow = StateGraph(ApprovalState)

    # Add nodes.
    workflow.add_node("risk_analysis", risk_analysis_node)
    workflow.add_node("auto_approve", auto_approve_node)
    workflow.add_node("human_review", human_review_node)

    # Start with risk analysis.
    workflow.add_edge(START, "risk_analysis")

    # Route based on risk.
    workflow.add_conditional_edges(
        "risk_analysis",
        route_after_risk_analysis,
        {
            "auto_approve": "auto_approve",
            "human_review": "human_review",
        },
    )

    # End after either auto approval or human review request.
    workflow.add_edge("auto_approve", END)
    workflow.add_edge("human_review", END)

    return workflow.compile()


def build_final_decision_graph():
    # Create graph for second phase:
    # human decision → final result.
    workflow = StateGraph(ApprovalState)

    # Add final decision node.
    workflow.add_node("final_decision", final_decision_node)

    # Start directly with final decision node.
    workflow.add_edge(START, "final_decision")

    # End workflow.
    workflow.add_edge("final_decision", END)

    return workflow.compile()