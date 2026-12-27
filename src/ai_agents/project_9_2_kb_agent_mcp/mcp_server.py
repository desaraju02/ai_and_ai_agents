import json
from mcp.server.mcpserver import MCPServer

from document_store import save_pdf_to_knowledge_base, search_knowledge_base
from guardrails import validate_user_question, sanitize_retrieved_text

mcp_server = MCPServer("knowledge_base_server")

@mcp_server.tool()
def search_company_knowledge_base(question: str) -> str:
    allowed, message = validate_user_question(question)
    if not allowed:
        return json.dumps(
            {
                "status": "blocked",
                "reason": message,
                "chunks":[]
            }
        )
    chunks = search_knowledge_base(question)
    if not chunks:
        return json.dumps(
            {
                "status": "not_found",
                "reason": "No chunks found",
                "chunks":[]
            }
        )
    safe_chunks = []
    for chunk in chunks:
        safe_chunks.append({
            "content": sanitize_retrieved_text(chunk["content"]),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"]
        })
    return json.dumps(
        {
            "status": "success",
            "reason": "Relevant chunks found",
            "chunks": safe_chunks
        },
        indent=2
    )

