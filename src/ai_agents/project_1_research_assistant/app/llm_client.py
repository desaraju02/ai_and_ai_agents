from openai import OpenAI
from .config import (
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


def call_llm(prompt: str) -> str:
    client, model, provider = get_client_and_model()
    if provider == "openai":
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": "You are a helpful AI research assistant."},
            {"role": "user", "content": prompt}],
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
    raise ValueError(f"Unsupported provider: {provider}")
