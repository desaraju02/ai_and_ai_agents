from prompts import build_summary_prompt
from tools import web_search
import gradio as gr
from llm_client import call_llm

def search_and_summarize(user_query: str):
    web_results = web_search(user_query)
    summary_prompt = build_summary_prompt(user_query, web_results)
    system_prompt = """
    You are an expert AI research assistant.
    You are tasked with summarizing  the web search results for a user query.
    
    """
    summary = call_llm(system_prompt + "\n\n" + summary_prompt)
    return summary

with gr.Blocks() as demo:

    # Project title.
    gr.Markdown("# AI Web Search Agent")

    # Project description.
    gr.Markdown(
        "Search the web and generate AI-powered summaries."
    )

    # User query input.
    query_input = gr.Textbox(
        label="Enter Search Topic",

        placeholder=(
            "Example: Latest trends in AI Agents"
        ),

        lines=3,
    )

    # Search button.
    search_button = gr.Button(
        "Run Web Search Agent"
    )

    # Output display.
    output = gr.Markdown(
        label="Agent Response"
    )

    # Run workflow when button clicked.
    search_button.click(
        fn=search_and_summarize,

        inputs=query_input,

        outputs=output,
    )


if __name__ == "__main__":
    # Launch local Gradio application.
    demo.launch()