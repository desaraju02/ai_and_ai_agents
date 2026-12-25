import yaml
from crewai import Crew, Task, Agent, Process
from config import get_openai_api_key, get_openai_model

def load_yaml_file(file_path: str):
    with open(file_path, "r") as file:
        return yaml.safe_load(file)

agents_config = load_yaml_file("./src/ai_agents/project_6_2_product_launch_crewai_sdk/agents.yaml")
tasks_config = load_yaml_file("./src/ai_agents/project_6_2_product_launch_crewai_sdk/tasks.yaml")

def create_product_launch_crew(product_idea: str):
    market_research_agent = Agent(
        role=agents_config["market_research_agent"]["role"],
        goal=agents_config["market_research_agent"]["goal"],
        backstory=agents_config["market_research_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model(),
    )
    strategy_agent = Agent(
        role=agents_config["strategy_agent"]["role"],
        goal=agents_config["strategy_agent"]["goal"],
        backstory=agents_config["strategy_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model(),
    )
    content_agent = Agent(
        role=agents_config["content_agent"]["role"],
        goal=agents_config["content_agent"]["goal"],
        backstory=agents_config["content_agent"]["backstory"],
        verbose=True,
        llm=get_openai_model()
    )


    market_research_task = Task(
        description=tasks_config["market_research_task"]["description"].format(product_idea=product_idea),
        expected_output=tasks_config["market_research_task"]["expected_output"],
        agent=market_research_agent
    )
    strategy_task = Task(
        description=tasks_config["strategy_task"]["description"],
        expected_output=tasks_config["strategy_task"]["expected_output"],
        agent=strategy_agent
    )
    content_task = Task(
        description=tasks_config["content_generation_task"]["description"],
        expected_output=tasks_config["content_generation_task"]["expected_output"],
        agent=content_agent
    )

    product_launch_team = Crew(
        agents=[market_research_agent, strategy_agent, content_agent],
        tasks=[market_research_task, strategy_task, content_task],
        verbose=True,
        process=Process.sequential,
    )
    return product_launch_team