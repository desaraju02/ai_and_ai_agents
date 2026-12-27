import json

from mcp.server.mcpserver import MCPServer

from database import create_demo_database, run_read_only_query
from guardrails import validate_sql_query, validate_user_question
from llm_service import call_llm
from prompts import build_sql_generation_prompt, build_summary_prompt


mcp_server = MCPServer("internal-data-server")

@mcp_server.tool()
def query_internal_sales_data(sql_query: str) -> str:
    is_allowed, message = validate_sql_query(sql_query)
    if not is_allowed:
        return json.dumps(
            {
                "status":"blocked",
                "reason": message,
                "data":[]
            }   
        )
    try:
        results = run_read_only_query(sql_query)
    except Exception as e:
        return json.dumps(
            {
                "status":"error",
                "reason": str(e),
                "data":[]
            }
        )
    return json.dumps(
        {
            "status":"success",
            "reason":"SQL Query executed successfully",
            "data":results
        },
        indent=2,
    )

if __name__ == "__main__":
    create_demo_database()
    mcp_server.run()

