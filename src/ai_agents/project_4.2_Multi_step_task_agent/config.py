import os
from dotenv import load_dotenv

load_dotenv()

def get_model_provider():
    return os.getenv("MODEL_PROVIDER", "openai")

def get_openai_api_key():
    return os.getenv("OPENAI_API_KEY")

def get_openai_model():
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def get_openai_temperature():
    return float(os.getenv("OPENAI_TEMPERATURE", 0.3))

def get_openai_max_tokens():
    return int(os.getenv("OPENAI_MAX_TOKENS", 4096))