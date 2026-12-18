import gradio as gr
from app.research_assistant import generate_research_report

def research_topic(topic: str) -> str:
    if not topic.strip():
        return "Please enter a topic to research."
    return generate_research_report(topic)

demo = gr.Interface(
    fn=research_topic,
    inputs=gr.Textbox(label="Topic", placeholder="Enter a topic to research", lines=3),
    outputs = gr.Markdown(label="Research Report"),
    title="AI Research Assistant",
    description="Enter a topic and the AI will generate a beginner-friendly structured research report.",
    theme="compact",
    )


if __name__ == "__main__":
    demo.launch()