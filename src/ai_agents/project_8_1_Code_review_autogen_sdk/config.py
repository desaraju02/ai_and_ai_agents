import os
from dotenv import load_dotenv

# Load variables from the .env file.
load_dotenv()


def get_model_provider() -> str:
    return os.getenv("MODEL_PROVIDER", "openai").lower()


def get_openai_api_key() -> str:
   
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in .env file.")

    return api_key


def get_openai_model() -> str:
    
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def get_deepseek_api_key() -> str:
   
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing in .env file.")

    return api_key


def get_deepseek_model() -> str:
   
    return os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

def get_developer_model() -> str:
    return os.getenv("DEVELOPER_MODEL", "gpt-4o")

def get_reviewer_model() -> str:
    return os.getenv("REVIEWER_MODEL", "gpt-4.1-mini")

def get_security_model() -> str:
    return os.getenv("SECURITY_MODEL", "gpt-4.1-mini")

def get_tester_model() -> str:
    return os.getenv("TESTER_MODEL", "gpt-4.o-mini")