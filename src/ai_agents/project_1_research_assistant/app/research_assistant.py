from .llm_client import call_llm
from .prompts import build_research_prompt


def generate_research_report(topic: str) -> str:
    prompt = build_research_prompt(topic)
    return call_llm(prompt)
