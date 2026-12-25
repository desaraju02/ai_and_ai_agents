import yaml
from crewai import Crew, Task, Agent, Process
from config import get_openai_api_key, get_openai_model


def load_yaml_file(file_path: str):
    with open(file_path, "r") as file:
        return yaml.safe_load(file)


agents_config = load_yaml_file("./src/ai_agents/project_6_sw_team_crewai_sdk/agents.yaml")
tasks_config = load_yaml_file("./src/ai_agents/project_6_sw_team_crewai_sdk/tasks.yaml")


def create_software_development_crew(user_requirements: str):

    developer_agent = Agent(
        role=agents_config["developer_agent"]["role"],
        goal=agents_config["developer_agent"]["goal"],
        backstory=agents_config["developer_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model(),
    )

    reviewer_agent = Agent(
        role=agents_config["reviewer_agent"]["role"],
        goal=agents_config["reviewer_agent"]["goal"],
        backstory=agents_config["reviewer_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model(),
    )

    tester_agent = Agent(
        role=agents_config["tester_agent"]["role"],
        goal=agents_config["tester_agent"]["goal"],
        backstory=agents_config["tester_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model(),
    )

    code_generation_task = Task(
        description=tasks_config["code_generation_task"]["description"].format(user_requirements=user_requirements),
        expected_output=tasks_config["code_generation_task"]["expected_output"],
        agent=developer_agent
    )

    code_review_task = Task(
        description=tasks_config["code_review_task"]["description"],
        expected_output=tasks_config["code_review_task"]["expected_output"],
        agent=reviewer_agent
    )

    testing_task = Task(
        description=tasks_config["testing_task"]["description"],
        expected_output=tasks_config["testing_task"]["expected_output"],
        agent=tester_agent
    )

    software_development_crew = Crew(
        agents=[developer_agent, reviewer_agent, tester_agent],
        tasks=[code_generation_task, code_review_task, testing_task],
        process=Process.sequential,
        verbose=True,
    )
    return software_development_crew