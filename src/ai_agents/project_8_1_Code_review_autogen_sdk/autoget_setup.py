import autogen
from config import get_developer_model, get_reviewer_model, get_security_model, get_tester_model, get_openai_api_key
from prompts import developer_agent_prompt, code_reviewer_prompt, security_reviewer_prompt, testing_agent_prompt


def build_llm_config(model_name: str, temperature: float = 0.2) :
    return {
        "config_list": [
            {
            "model": model_name,
            "api_key": get_openai_api_key()
            }
        ],
        "temperature": temperature
    }


def get_agent_model_summary() -> str:
    # This text will be displayed in UI so that we can see which model each agent uses.
    return f"""
    # Agent Model Configuration

    | Agent | Model |
    |---|---|
    | Developer Agent | `{get_developer_model()}` |
    | Code Reviewer Agent | `{get_reviewer_model()}` |
    | Security Reviewer Agent | `{get_security_model()}` |
    | Testing Agent | `{get_tester_model()}` |
    """

def create_code_review_group():
    developer_model = get_developer_model()
    reviewer_model = get_reviewer_model()
    security_model = get_security_model()
    tester_model = get_tester_model()

        # Print models in terminal 
    print("\n=== Agent Model Configuration ===")
    print(f"Developer Agent Model: {developer_model}")
    print(f"Code Reviewer Agent Model: {reviewer_model}")
    print(f"Security Reviewer Agent Model: {security_model}")
    print(f"Testing Agent Model: {tester_model}")

    developer_agent = autogen.AssistantAgent(
        name="DeveloperAgent",
        system_message=developer_agent_prompt(),
        llm_config=build_llm_config(developer_model, temperature=0.2)
    )

    reviewer_agent = autogen.AssistantAgent(
        name="ReviewerAgent",
        system_message=code_reviewer_prompt(),
        llm_config=build_llm_config(reviewer_model, temperature=0.4)
    )

    security_agent = autogen.AssistantAgent(
        name="SecurityAgent",
        system_message=security_reviewer_prompt(),
        llm_config=build_llm_config(security_model, temperature=0.2)
    )

    tester_agent = autogen.AssistantAgent(
        name="TesterAgent",
        system_message=testing_agent_prompt(),
        llm_config=build_llm_config(tester_model, temperature=0.2)
    )

      # User Proxy starts the conversation.
    #a special AutoGen agent that represents the user/human side of the conversation.

    user_proxy = autogen.UserProxyAgent(
        name="UserProxy",  #agent name
        human_input_mode="ALWAYS", #NEVER,ALWAYS, TERMINATE are other mode . whether AutoGen pauses and asks the real human for input.
        code_execution_config=False #“Do NOT execute Python code.”
    )

        # Create shared group chat. It stores agents and conversation messages
    group_chat = autogen.GroupChat(
        agents=[
            user_proxy,
            developer_agent,
            reviewer_agent,
            security_agent,
            tester_agent,
        ],
        messages=[],
        max_round=12 #the maximum number of conversation rounds allowed in the AutoGen group chat.
    )

    # Manager controls the group conversation: agent communication, turn-taking, message routing, discussion progression
    manager = autogen.GroupChatManager(
        groupchat=group_chat,
        llm_config=build_llm_config(
            model_name=developer_model,
            temperature=0.2
        )
    )

    return user_proxy, manager

