# Run Mistral models and Studio MCP in Nodecode CLI

Configure the open-source Nodecode CLI to call Mistral reasoning models over the Chat Completions API and connect to the Mistral Studio MCP server over Streamable HTTP.

Author: Foresight Labs ([@ThomShark](https://github.com/ThomShark)).

> **Note:** Mistral API keys are workspace-scoped. Every MCP tool exposed by `https://api.mistral.ai/mcp` runs with the permissions granted to your key. Nodecode `0.1.23` does not enforce per-tool allow or deny lists in `nodecode-mcp`, so create a workspace key scoped to the access you want the agent to hold.

## Prerequisites

To complete this cookbook, you will need:

- Linux (`x86_64`, glibc 2.34 or later), macOS (Apple Silicon macOS 11 or later, or Intel macOS 10.15 or later), or Windows (`x86_64`) with PowerShell.
- A [Mistral Studio](https://console.mistral.ai/) account and API key with access to a Mistral chat model and the [Mistral MCP server](https://docs.mistral.ai/resources/mcp).
- `curl` (optional) to probe the MCP endpoint before launching the CLI.

## Environment setup

Install the Nodecode CLI, enable its bundled Streamable HTTP MCP cell, and export your Mistral API key in the shell environment.

### Install

Install [Nodecode CLI](https://nodecode.ai/docs/install) (tested with `nodecode 0.1.23`, [MIT source on GitHub](https://github.com/nodecode-ai/nodecode)) and enable the bundled [nodecode-mcp](https://github.com/nodecode-ai/cells/tree/main/tools/nodecode-mcp) cell.

```bash
curl -fsSL https://nodecode.ai/install.sh | sh
nodecode --version
nodecode add nc://mcp
```

On Windows PowerShell, install the CLI with `irm https://nodecode.ai/install.ps1 | iex`, then run `nodecode add nc://mcp`.

### Required environment variables

Export your Mistral API key in the environment that launches Nodecode so neither the model provider nor the MCP server stores a literal secret in `~/.nodecode/config.jsonc`.

```bash
export MISTRAL_API_KEY="your_api_key"
```

Nodecode resolves `<PROVIDER_ID>_API_KEY` automatically for the `mistral` provider, and `nodecode-mcp` expands `${MISTRAL_API_KEY}` in request headers on each connection. If you run the background `nodecode gateway` service (which does not inherit interactive shell variables), store the key in a `0600` file such as `~/.secrets/mistral` and reference it as `${file:~/.secrets/mistral}`.

## 1. Configure Mistral as a provider

Add a `mistral` entry under `providers` and set `general.default_model` in `~/.nodecode/config.jsonc`. Nodecode speaks the [Mistral Chat Completions API](https://docs.mistral.ai/inference/conversations/chat-completion) over its `openai-completions` dialect and passes `--effort` as `reasoning_effort`.

```jsonc
{
  "general": {
    "default_model": {
      "provider": "mistral",
      "model": "mistral-large-4-0",
      "effort": "high"
    }
  },
  "providers": {
    "mistral": {
      "sdk": "openai-completions",
      "base_url": "https://api.mistral.ai/v1"
    }
  }
}
```

Nodecode includes two Mistral-specific wire behaviors for `api.mistral.ai` (see [Nodecode models and providers](https://nodecode.ai/docs/models) and [Mistral Reasoning](https://docs.mistral.ai/inference/conversations/reasoning)):

- Multi-turn chat payloads omit the non-standard `reasoning_content` field on assistant messages so Mistral's schema validation does not return `422 extra_forbidden`.
- Streamed `delta.content` chunk lists containing `thinking` and `text` items are parsed natively across reasoning turns.

Choose a model and effort level that fit your workload:

| Model ID | Supported `effort` values | Best suited for |
| --- | --- | --- |
| [`mistral-large-4-0`](https://docs.mistral.ai/models/mistral-large-4-0) | `low`, `medium`, `high` | Complex coding, architecture, and multi-step tool use |
| [`mistral-medium-3-5`](https://docs.mistral.ai/models/mistral-medium-3-5-26-04) | `none`, `high` | Balanced agentic workflows with optional reasoning |
| [`mistral-small-2603`](https://docs.mistral.ai/models/mistral-small-4-0-26-03) | `none`, `high` | Fast, lower-cost turns and simple tool queries |

## 2. Connect the Mistral Studio MCP server

Add `mistralai` under `mcp.servers` in the same `~/.nodecode/config.jsonc` file so Nodecode connects to `https://api.mistral.ai/mcp` over the [Model Context Protocol](https://modelcontextprotocol.io) Streamable HTTP transport.

```jsonc
{
  "general": {
    "default_model": {
      "provider": "mistral",
      "model": "mistral-large-4-0",
      "effort": "high"
    }
  },
  "providers": {
    "mistral": {
      "sdk": "openai-completions",
      "base_url": "https://api.mistral.ai/v1"
    }
  },
  "mcp": {
    "servers": {
      "mistralai": {
        "url": "https://api.mistral.ai/mcp",
        "headers": {
          "Authorization": "Bearer ${MISTRAL_API_KEY}"
        }
      }
    }
  }
}
```

An entry with `url` and no `command` uses Streamable HTTP automatically (`Content-Type: application/json`, `Accept: application/json, text/event-stream`, protocol version negotiation, and `Mcp-Session-Id` session tracking). Header values are masked in error and status output, and cached tool schemas written to `~/.nodecode/mcp/mistralai.tools.json` never store credentials.

Before starting the CLI, you can verify that your key reaches the endpoint with a `tools/list` probe:

```bash
curl https://api.mistral.ai/mcp   -H "Authorization: Bearer $MISTRAL_API_KEY"   -H "Content-Type: application/json"   -H "Accept: application/json, text/event-stream"   -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {}
  }'
```

## 3. Verify the connection and inspect Studio tools

Launch Nodecode and confirm that the `mistralai` server connects and registers its remote tools inside the `mcp:` namespace.

1. Start an interactive session in the terminal where `MISTRAL_API_KEY` is exported.

```bash
nodecode
```

2. Run `/mcp` in the session to view every configured server, then select `mistralai` (or run `/mcp mistralai`) to inspect its status and toggle or restart the connection.
3. Ask the session to inspect its live MCP catalog, or run these forms directly through `eval`:

```lisp
(mcp:status)
(mcp:tools "mistralai")
(mcp:instructions "mistralai")
```

Every remote tool reported by `tools/list` becomes a callable Lisp function named `mcp:mistralai/<tool-name>` in kebab-case with keyword arguments mapped to its JSON input schema. The exact tool list depends on your workspace features and API key permissions:

| Studio capability | Example operations exposed over MCP |
| --- | --- |
| **Documentation** | Search `docs.mistral.ai` and read documentation pages as Markdown |
| **Connectors** | List workspace connectors, inspect exposed tools, and run connector test calls |
| **Libraries and Search** | Manage document libraries, search indexes, and ingestion runs |
| **Prompts and Skills** | List and version Studio prompts and browse or update Skills |
| **Workflows** | List, deploy, start, signal, and inspect workflow executions and logs |
| **Observability and Evaluations** | Search traces, spans, and logs, and inspect evaluation runs and datasets |
| **Apps and Billing** | Inspect deployed apps, gateway logs, plan budgets, and monthly spend |

## 4. Run a Mistral workflow with Studio MCP tools

Run a one-shot prompt from the command line that pairs a Mistral reasoning model with the Mistral Studio MCP server, or switch to a smaller model for quick lookups.

```bash
nodecode --model mistral/mistral-large-4-0 --effort high --   "Use the mistralai MCP documentation tools to verify the supported reasoning_effort values for mistral-medium-3-5 and summarize how multi-turn thinking chunks should be handled."
```

Override the model or effort level per run without editing `~/.nodecode/config.jsonc`:

```bash
nodecode --model mistral/mistral-small-2603 --effort none --   "List the connectors currently configured in my Mistral Studio workspace using the mistralai MCP server."
```

For scripted or CI automation, `nodecode rpc` drives the same configuration and MCP cell over newline-delimited JSON on stdin and stdout. See the [Nodecode configuration reference](https://nodecode.ai/docs/config) for live updates and `(restart-cells "mcp")` after rotating credentials.

### Troubleshooting

Use the table below to resolve common connection or configuration errors.

| Problem | Cause | Solution |
| --- | --- | --- |
| `401 {"detail":"Invalid API Key"}` | `MISTRAL_API_KEY` is unset, misspelled, or revoked. | Export an active workspace key in the launching shell and restart the server from `/mcp`. |
| Background `nodecode gateway` cannot resolve `${MISTRAL_API_KEY}` | System services do not inherit interactive shell exports. | Write the key to a `0600` file and set `"Authorization": "Bearer ${file:~/.secrets/mistral}"`. |
| `provider mistral names no sdk` | `providers.mistral` is missing `sdk` or `base_url`. | Set `"sdk": "openai-completions"` and `"base_url": "https://api.mistral.ai/v1"` in `~/.nodecode/config.jsonc`. |
| Workspace tools such as Apps or Observability are missing | Those capabilities are disabled for the workspace or excluded by key permissions. | Verify feature access in [Mistral Studio](https://console.mistral.ai/), then select **Restart it** in `/mcp`. |

## Clean up

Remove the Mistral MCP server configuration and cached tool catalog when you no longer need workspace access from the CLI.

1. Remove `mcp.servers.mistralai` from `~/.nodecode/config.jsonc` manually, or remove it from inside a Nodecode session:

```lisp
(config-set '("mcp" "servers" "mistralai") :remove)
(restart-cells "mcp")
```

2. Delete the cached tool metadata file and clear the exported variable from your shell:

```bash
rm -f ~/.nodecode/mcp/mistralai.tools.json
unset MISTRAL_API_KEY
```

If you stored a key file for `nodecode gateway`, remove `~/.secrets/mistral` as well.

## Summary

You configured Nodecode CLI (`0.1.23`) to run Mistral reasoning models through `api.mistral.ai/v1` and connected its `nodecode-mcp` cell to Mistral Studio's Streamable HTTP MCP server at `https://api.mistral.ai/mcp`.

**What you built:**

- A `~/.nodecode/config.jsonc` setup connecting Nodecode CLI to Mistral's Chat Completions API with `reasoning_effort` and automatic multi-turn thinking-chunk handling.
- A secret-safe Streamable HTTP MCP connection from `nodecode-mcp` to Mistral Studio with `/mcp` status inspection and `mcp:mistralai/*` tool discovery.
- Reproducible CLI commands for combining Mistral reasoning models with live Studio MCP tools.

**Mistral features used:**

- Mistral Chat Completions API (`https://api.mistral.ai/v1`) and `reasoning_effort`
- Mistral Studio MCP server (`https://api.mistral.ai/mcp`, Streamable HTTP)
- Mistral Large 4 (`mistral-large-4-0`), Mistral Medium 3.5 (`mistral-medium-3-5`), and Mistral Small 4 (`mistral-small-2603`)

**Other services:**

- [Nodecode CLI](https://nodecode.ai/docs/install) (`0.1.23`, [nodecode.ai](https://nodecode.ai/))
- [nodecode-mcp](https://github.com/nodecode-ai/cells/tree/main/tools/nodecode-mcp) (bundled Streamable HTTP MCP client cell)

Review workspace tool capabilities and key permissions in the [Mistral MCP documentation](https://docs.mistral.ai/resources/mcp).
