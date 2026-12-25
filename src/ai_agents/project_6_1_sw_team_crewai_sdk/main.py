import gradio as gr
from crew_setup import create_software_development_crew

def run_software_development_crew(user_requirements: str):
    crew = create_software_development_crew(user_requirements)
    result = crew.kickoff()
    return str(result)


with gr.Blocks() as demo:
    # Project title.
    gr.Markdown("# AI Software Engineering Team — CrewAI")

    # Project description.
    gr.Markdown(
        "Multi-agent AI software engineering workflow using CrewAI."
    )

    # User requirement input.
    requirement_input = gr.Textbox(
        label="Software Requirement",

        placeholder=(
            "Example: Create a Python calculator application "
            "with add, subtract, multiply, and divide operations."
        ),

        lines=6,
    )

    # Run button.
    run_button = gr.Button(
        "Run AI Software Team"
    )

    # Output display.
    output = gr.Markdown(
        label="Software Engineering Output"
    )

    # Execute workflow.
    run_button.click(
        fn=run_software_development_crew,

        inputs=requirement_input,

        outputs=output,
    )


if __name__ == "__main__":
    # Launch local Gradio application.
    demo.launch()