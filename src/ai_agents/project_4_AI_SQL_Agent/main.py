from llm_client import call_llm
import gradio as gr
from prompts import build_sql_generation_prompt, build_sql_explanation_prompt, build_sql_optimization_prompt, build_sql_debug_prompt

def process_sql_request(task_type: str, user_input: str, database_type: str):
    """
       Process a SQL request based on the task type.
    Args:
        task_type: The type of task to perform.
        user_input: The user input to process.
        database_type: The type of database to use.
    Returns:
        The result of the task.
    """

    system_prompt = """
    You are an expert SQL engineer.
    You have deep knowledge of databases, optimization techniques, debugging techniques, performance tuning and SQL best practices and education.
    You are able to generate, explain, optimize and debug SQL queries.
    """
    prompt = ""
    if task_type == "Generate SQL":
        prompt = build_sql_generation_prompt(user_input, database_type)
        
    elif task_type == "Explain SQL":
        prompt = build_sql_explanation_prompt(user_input)
        
    elif task_type == "Optimize SQL":
        prompt = build_sql_optimization_prompt(user_input)
       
    elif task_type == "Debug SQL":
        prompt = build_sql_debug_prompt(user_input)
    else:
        raise ValueError(f"Invalid task type: {task_type}")
    
    return call_llm(system_prompt + prompt)


with gr.Blocks() as demo:

    # Project title.
    gr.Markdown("# AI SQL Assistant")

    # Project description.
    gr.Markdown(
        "Generate, explain, optimize, and debug SQL queries using AI."
    )

    # Task selection dropdown.
    task_dropdown = gr.Dropdown(
        choices=[
            "Generate SQL",
            "Explain SQL",
            "Optimize SQL",
            "Debug SQL",
        ],

        label="Select Task",

        value="Generate SQL",
    )

    # Database selection dropdown.
    database_dropdown = gr.Dropdown(
        choices=[
            "PostgreSQL",
            "MySQL",
            "Oracle",
            "Snowflake",
            "SQL Server",
        ],

        label="Database Type",

        value="PostgreSQL",
    )

    # User input textbox.
    user_input = gr.Textbox(
        label="Enter Request or SQL Query",

        placeholder=(
            "Example: Generate SQL to find top 5 customers by revenue"
        ),

        lines=12,
    )

    # Process button.
    process_button = gr.Button(
        "Run AI SQL Assistant"
    )

    # Output display.
    output = gr.Markdown(
        label="AI SQL Response"
    )

    # Run workflow when button clicked.
    process_button.click(
        fn=process_sql_request,

        inputs=[
            task_dropdown,
            database_dropdown,
            user_input,
        ],

        outputs=output,
    )


if __name__ == "__main__":
    # Launch local Gradio app.
    demo.launch()