import gradio as gr
from autoget_setup import create_code_review_group, get_agent_model_summary

def run_code_review(code_input: str):
    user_proxy, manager = create_code_review_group()
    review_request = f""" 
        Review the following code collaboratively by the following agents:

        Code: {code_input}

        Workflow:
        1. DeveloperAgent will write the code and explains the code
        2. ReviewerAgent will review the code and provide feedback
        3. SecurityAgent will review the code and provide feedback about the security risks
        4. TesterAgent will review the code and suggests improvements for the code
        

        Each agent should clearly indentify its role before responding.
        Keep the discussion practical and professional.

        """

    user_proxy.initiate_chat(
        manager,
        message=review_request
    )

    messages = manager.groupchat.messages

    # Start final output with model configuration.
    final_output = get_agent_model_summary()

    final_output += "\n---\n\n# Collaborative Code Review\n\n"

    # Convert AutoGen messages into readable Markdown.
    for message in messages:
        # Skip empty/internal messages.
        if "content" not in message:
            continue

        # Get speaker/agent name.
        speaker = message.get("name", "Unknown")

        # Get message content.
        content = message["content"]

        # Add speaker and content to final output.
        final_output += f"## {speaker}\n\n"
        final_output += f"{content}\n\n"

    return final_output



with gr.Blocks() as demo:
    # Page title.
    gr.Markdown("# Collaborative Code Review Agents — AutoGen")

    # Page description.
    gr.Markdown(
        "Multiple AI agents review Python code collaboratively. "
        "Each agent can use a different model/provider."
    )

    # Code input area.
    code_input = gr.Textbox(
        label="Python Code",
        placeholder="Paste Python code here...",
        lines=20,
    )

    # Button.
    run_button = gr.Button("Run Collaborative Review")

    # Output area.
    output = gr.Markdown(label="Collaborative Review Output")

    # Connect button to function.
    run_button.click(
        fn=run_code_review,
        inputs=code_input,
        outputs=output,
    )


if __name__ == "__main__":
    demo.launch()
