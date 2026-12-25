import os

import gradio as gr
from agents import Agent, Runner, set_default_openai_key
from config import get_openai_api_key, get_openai_model, get_deepseek_api_key, get_deepseek_model, get_tavily_api_key
from prompts import get_research_agent_instructions
from tools import web_search, tavilyweb_search

set_default_openai_key(get_openai_api_key())

def create_research_agent() -> Agent:
    
    return Agent(
        name="Research Copilot",
        instructions=get_research_agent_instructions(),
        tools=[tavilyweb_search],
        model=get_openai_model(),
    )

async def run_research_copilot(topic: str) -> str:
    if not topic.strip():
        return "Please provide a topic to research."
    agent = create_research_agent()
    user_prompt  = f"Research the topic and produce a detailed summary of the topic. The topic is: {topic}"

    result = await Runner.run(agent, user_prompt)
    return result.final_output if result.final_output else "No response from the agent."




with gr.Blocks() as demo:
    # Page title.
    gr.Markdown("# Research Copilot — OpenAI Agents SDK")

    # Page description.
    gr.Markdown(
        "Enter a topic. The agent can use a web search tool and generate a research report."
    )

    # Topic input box.
    topic_input = gr.Textbox(
        label="Research Topic",
        placeholder="Example: Future of AI agents in enterprise automation",
        lines=4,
    )

    # Button to run the agent.
    run_button = gr.Button("Run Research Copilot")

    # Output area.
    output = gr.Markdown(label="Research Report")

    # When button is clicked, run the agent.
    run_button.click(
        fn=run_research_copilot,
        inputs=topic_input,
        outputs=output,
    )


if __name__ == "__main__":
    # Launch local Gradio app.
    demo.launch()