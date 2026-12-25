import os
import gradio as gr
from agents import Agent, Runner, set_default_openai_key

from config import get_model_provider, get_openai_api_key, get_openai_model, get_deepseek_api_key, get_deepseek_model, get_tavily_api_key

from prompts import get_support_agent_instructions
from tools import lookup_support_policy

set_default_openai_key(get_openai_api_key())

def create_customer_agent() -> Agent:
    return Agent(
        name="Customer Support Agent",
        instructions=get_support_agent_instructions(),
        tools=[lookup_support_policy],
        model=get_openai_model())


async def handle_customer_support_messages(customer_message: str) -> str:
    if not customer_message.strip():
        return "Please provide a customer message to classify."
    agent = create_customer_agent()
    user_prompt = f"Analyze the following customer message and generate a support response: {customer_message}"
    result = await Runner.run(agent, user_prompt)
    return result.final_output if result.final_output else "No response from the agent."

with gr.Blocks() as demo:
    # Page title.
    gr.Markdown("# Customer Support Agent — OpenAI Agents SDK")

    # Page description.
    gr.Markdown(
        "Paste a customer message. The AI agent will classify the issue, "
        "check support policy, draft a response, and recommend escalation."
    )

    # Customer message input box.
    customer_input = gr.Textbox(
        label="Customer Message",
        placeholder=(
            "Example: I was charged twice this month and I need a refund immediately."
        ),
        lines=10,
    )

    # Button to run the support agent.
    run_button = gr.Button("Analyze Support Request")

    # Output area.
    output = gr.Markdown(label="Support Agent Output")

    # When button is clicked, call the async agent function.
    run_button.click(
        fn=handle_customer_support_messages,
        inputs=customer_input,
        outputs=output,
    )


if __name__ == "__main__":
    # Launch local Gradio application.
    demo.launch()