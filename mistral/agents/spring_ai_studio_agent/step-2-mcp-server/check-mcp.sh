#!/bin/sh
# Calls the MCP server as an MCP client would: open a session, list the tools, call one.
# Reads ASSISTANT_MCP_TOKEN from the cookbook's .env file, one folder up.
set -a
. "$(dirname "$0")/../.env"
set +a
MCP=${MCP_URL:-http://localhost:8080/mcp}
H_AUTH="Authorization: Bearer $ASSISTANT_MCP_TOKEN"
H_JSON="Content-Type: application/json"
H_ACCEPT="Accept: application/json, text/event-stream"

# 1. initialize: the server answers with the MCP session's ID in a header.
SESSION=$(curl -s -D - -o /dev/null "$MCP" -H "$H_AUTH" -H "$H_JSON" -H "$H_ACCEPT" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"1.0"}}}' \
  | grep -i '^mcp-session-id' | cut -d' ' -f2 | tr -d '\r')
curl -s "$MCP" -H "$H_AUTH" -H "$H_JSON" -H "$H_ACCEPT" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'

# 2. The tools, with the descriptions and JSON schemas derived from @Tool and @ToolParam.
curl -s "$MCP" -H "$H_AUTH" -H "$H_JSON" -H "$H_ACCEPT" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'

# 3. A tool call, which runs DocumentService.search.
curl -s "$MCP" -H "$H_AUTH" -H "$H_JSON" -H "$H_ACCEPT" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_documents","arguments":{"query":"network"}}}'

# 4. Without the token, the server refuses the request.
curl -s -o /dev/null -w 'without the token: HTTP %{http_code}\n' "$MCP" -H "$H_JSON" -H "$H_ACCEPT" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
