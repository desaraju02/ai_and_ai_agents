import gradio as gr
from openai import OpenAI

from config import get_openai_api_key, get_openai_model, get_openai_temperature, get_openai_max_tokens, get_model_provider

def get_client_and_model():
    client = OpenAI(api_key=get_openai_api_key())
    model = get_openai_model()
    provider = get_model_provider()
    return client, model, provider


# Build the promt   
def build_email_prompt(email_type: str, tone: str, purpose: str, additional_context: str) -> str:
    return f"""
    You are a helpful assistant that generates emails.
    Generate an email using the tone, purpose and additional context, if applicable:
    Email Type: {email_type}
    Tone: {tone}
    Purpose: {purpose}
    Additional Context: {additional_context}
  
    Instructions:
    i. Generate a strong subject line
    ii.Write a professional email body
    iii. Keep formatting clean and professional
    iv. Use the tone and purpose to guide the email content
    v. If additional context is provided, use it to guide the email content
    vi. Keep the email concise and to the point
    vii. Keep the email professional and friendly
    viii. Keep the email easy to read and understand
    ix. Keep the email grammatically correct
    x. Keep the email consistent with the tone and purpose


    Return the output using the following structure:
    Subject: <subject line>
    Body: <email body>
    """

def generate_email(email_type: str, tone: str, purpose: str, additional_context: str) -> str:
    client, model, provider = get_client_and_model()
    prompt = build_email_prompt(email_type, tone, purpose, additional_context)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": prompt}],
        temperature=get_openai_temperature(),
        max_tokens=get_openai_max_tokens(),
    )
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("OpenAI returned an empty message content")
    if response.usage is not None:
        print("\n Token Usage:")
        print(f"Prompt Tokens: {response.usage.prompt_tokens}")
        print(f"Completion Tokens: {response.usage.completion_tokens}")
        print(f"Total Tokens: {response.usage.total_tokens}")
    return content


demo = gr.Interface(
    fn=generate_email,
    inputs=[gr.Dropdown(label="Email Type", choices=["Formal", "Informal", "Business", "Personal", "Interview"]), 
    gr.Dropdown(label="Tone", choices=["Professional", "Friendly", "Formal", "Informal"]), 
     gr.Textbox(
            label="Purpose of the Email",

            placeholder=(
                "Example: Request feedback "
                "after technical interview."
            ),

            lines=4,
        ),
    gr.Textbox(label="Additional Context", placeholder="Enter additional context", lines=3)],
    outputs=gr.Markdown(
        label="Generated Email"
    ),

    title="AI Email Generator",

    description=(
        "Generate professional emails using AI."
    ),
    theme="compact",
)
if __name__ == "__main__":
    demo.launch()