from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from llm_service import call_llm
from policies import lookup_support_policy
from prompts import (
    build_classification_prompt,
    build_escalation_prompt,
    build_response_prompt,
)


class CustomerSupportState(TypedDict):
    customer_message: str
    category: str
    priority: str
    sentiment: str
    policy_guidance: str
    draft_response: str
    final_response: str
    escalation_needed: str


def parse_classification_output(classification_text: str) -> dict[str, str]:
    parsed = {
        "category": "General Inquiry",
        "priority": "Medium",
        "sentiment": "Calm",
    }

    lines = classification_text.splitlines()
    for line in lines:
        if line.lower().strip().startswith("category:"):
            parsed["category"] = line.split(":", 1)[1].strip()
        elif line.lower().strip().startswith("priority:"):
            parsed["priority"] = line.split(":", 1)[1].strip()
        elif line.lower().strip().startswith("sentiment:"):
            parsed["sentiment"] = line.split(":", 1)[1].strip()

    return parsed


def classify_ticket_node(state: CustomerSupportState) -> dict[str, str]:
    prompt = build_classification_prompt(state["customer_message"])
    system_prompt = "You are an expert customer support ticket classifier. Classify the following customer message."
    classification_output = call_llm(system_prompt, prompt)
    parsed = parse_classification_output(classification_output)
    return {"category": parsed["category"], "priority": parsed["priority"], "sentiment": parsed["sentiment"]}


def lookup_policy_node(state: CustomerSupportState) -> dict[str, str]:
    policy_guidance = lookup_support_policy(state["category"])
    return {"policy_guidance": policy_guidance}


def generate_response_node(state: CustomerSupportState) -> dict[str, str]:
    prompt = build_response_prompt(state["customer_message"], state["category"], state["priority"], state["policy_guidance"])
    system_prompt = "You are a professional customer support specialist. Generate a response for the following customer message."
    response_output = call_llm(system_prompt, prompt)
    return {"draft_response": response_output}


def escalation_check_node(state: CustomerSupportState) -> dict[str, str]:
    prompt = build_escalation_prompt(state["customer_message"], state["category"], state["priority"], state["draft_response"])
    system_prompt = "You are a Senior Support Operations Manager. Check if the following customer message requires escalation."
    escalation_output = call_llm(system_prompt, prompt)
    escalation_needed = escalation_output.strip().upper()
    if escalation_needed not in ["YES", "NO"]:
        raise ValueError("Invalid escalation output. Expected 'YES' or 'NO'.")
    return {"escalation_needed": escalation_needed}


def human_escalation_node(state: CustomerSupportState) -> dict[str, str]:
    final_response = f"""Customer Message: {state['customer_message']}
        Category: {state['category']}
        Priority: {state['priority']}
        Policy Guidance: {state['policy_guidance']}
        Draft Response: {state['draft_response']}
        Escalation Needed: {state['escalation_needed']}
        Escalation Decision: Human Escalation Required
        """

    return {"final_response": final_response}


def auto_resolve_node(state: CustomerSupportState) -> dict[str, str]:
    final_response = f"""Customer Message: {state['customer_message']}
    Category: {state['category']}
    Priority: {state['priority']}
    Sentiment: {state['sentiment']}
    Policy Guidance: {state['policy_guidance']}
    Customer Response: {state['draft_response']}
    Escalation Decision: No Human Escalation Required
   """
    return {"final_response": final_response}


def route_to_escalation_node(
    state: CustomerSupportState,
) -> Literal["human_escalation", "auto_resolve"]:
    if state["escalation_needed"] == "YES":
        return "human_escalation"

    return "auto_resolve"


def build_support_graph():
    workflow = StateGraph(CustomerSupportState)
    workflow.add_node("classify_ticket", classify_ticket_node)
    workflow.add_node("lookup_policy", lookup_policy_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("escalation_check", escalation_check_node)
    workflow.add_node("human_escalation", human_escalation_node)
    workflow.add_node("auto_resolve", auto_resolve_node)
    workflow.add_edge(START, "classify_ticket")
    workflow.add_edge("classify_ticket", "lookup_policy")
    workflow.add_edge("lookup_policy", "generate_response")
    workflow.add_edge("generate_response", "escalation_check")
    workflow.add_conditional_edges(
        "escalation_check",
        route_to_escalation_node,
        {
            "human_escalation": "human_escalation",
            "auto_resolve": "auto_resolve",
        },
    )
    workflow.add_edge("human_escalation", END)
    workflow.add_edge("auto_resolve", END)
    return workflow.compile()

