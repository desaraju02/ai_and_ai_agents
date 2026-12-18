import gradio as gr
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from config import (
    get_model_provider,
    get_openai_api_key,
    get_openai_max_tokens,
    get_openai_model,
    get_openai_temperature,
)


def get_client_and_model():
    client = OpenAI(api_key=get_openai_api_key())
    model = get_openai_model()
    provider = get_model_provider()
    return client, model, provider


def format_history(history: list[dict[str, str]]) -> str:
    formatted_history = ""
    for message in history:
        role = message["role"]
        content = message["content"]
        if role == "user":
            formatted_history += f"**User:** {content}\n"
        elif role == "assistant":
            formatted_history += f"Assistant: {content}\n"
    return formatted_history


def generate_response(message: str, history: list[dict[str, str]]):
    client, model, _provider = get_client_and_model()
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "You are a helpful AI chatbot."}
    ]
    for item in history:
        role = item["role"]
        if role == "user":
            messages.append({"role": "user", "content": item["content"]})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": item["content"]})
    messages.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=get_openai_temperature(),
        max_tokens=get_openai_max_tokens(),
    )
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("OpenAI returned an empty message content")

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": content})
    
    return "", format_history(history), history

def clear_history(history: list[dict[str, str]]):
    return [], "No conversation history yet.", []

with gr.Blocks() as demo:
    gr.Markdown("# AI Chatbot (Basic)")

    gr.Markdown(
        "Ask questions and chat with the AI assistant. "
        "This version uses Markdown chat history to avoid Gradio version issues."
    )

    chat_display = gr.Markdown(
        value="No conversation yet.",
        label="Conversation",
    )

    user_input = gr.Textbox(
        label="Your Message",
        placeholder="Ask anything...",
        lines=2,
    )

    send_button = gr.Button("Send")
    clear_button = gr.Button("Clear Conversation")

    state = gr.State([])

    send_button.click(
        fn=generate_response,
        inputs=[user_input, state],
        outputs=[user_input, chat_display, state],
    )

    clear_button.click(
        fn=clear_history,
        outputs=[user_input, chat_display, state],
    )


if __name__ == "__main__":
    demo.launch()
