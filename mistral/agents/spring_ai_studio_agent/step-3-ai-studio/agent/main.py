import os

from mistralai import agents

agent = agents.Agent(
    name="documents-assistant",
    model="mistral-large-4",
    instructions=(
        "You help users find information in the application's documents. "
        "Search with one or two English keywords, read only the documents you need, then answer. "
        "Never invent a document or its content. Cite the document IDs you used. "
        "Answer in the user's language."
    ),
    mcps={
        "documents": agents.RemoteMCP(
            # The back-end's MCP server, as the worker that runs the agent reaches it.
            url=os.environ.get("DOCUMENTS_MCP_URL", "http://localhost:8080/mcp"),
            namespace="documents",
            # The NAME of the environment variable that holds "Bearer <token>", never the token itself.
            auth_header_env_vars={"Authorization": "DOCUMENTS_MCP_AUTH"},
        )
    },
)
