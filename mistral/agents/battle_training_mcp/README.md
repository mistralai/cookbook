# Building a `battle.training` Autonomous Bot with Mistral AI & MCP

This cookbook shows how to connect **Mistral AI** (`codestral-latest` / `mistral-large-latest`) to the live [battle.training](https://battle.training/) Streamable HTTP MCP server (`https://api.battle.training/mcp`) to generate, validate, and locally benchmark Season 3 JavaScript squad controllers.

## What You'll Build

1. **Live MCP Tool Discovery:** Calls `tools/list`, `get_starter`, and `controller_api` on `https://api.battle.training/mcp` using JSON-RPC 2.0 over Streamable HTTP (no authentication required for read-only discovery).
2. **Mistral Code Synthesis:** Sends the Season 3 rules and starter controller to Mistral AI (using the official `mistralai` Python SDK with a standard-library HTTPS fallback) to synthesize an improved deterministic ES module controller.
3. **Static Validation & Local Simulation:** Verifies controller lifecycle hooks (`hello`, `tick`) and determinism constraints, then optionally runs a local match against `house-starter` via the official `battle.training` Node.js SDK (`local-test.mjs`).

## Prerequisites

- Python 3.10+
- Optional: Node.js 18+ (for local simulation with `--seeds > 0`)
- Optional: a `MISTRAL_API_KEY` from [console.mistral.ai](https://console.mistral.ai/) (not required for `--dry-run`)

## Quick Start

### 1. Install dependencies (optional for `--dry-run`)

```bash
pip install -r requirements.txt
```

### 2. Run in credential-free `--dry-run` mode

Verifies live MCP connectivity, fetches the Season 3 starter controller, validates it, and runs a 1-seed local simulation against `house-starter`:

```bash
python3 mistral_battle_agent.py --dry-run --seeds 1 --out starter_snapshot.mjs
```

### 3. Generate and benchmark a custom bot with Mistral AI

```bash
export MISTRAL_API_KEY="your-mistral-api-key"
python3 mistral_battle_agent.py \
  --model codestral-latest \
  --strategy "Combined arms focus-fire with early flank and centre-hill capture" \
  --seeds 4 \
  --out my_mistral_bot.mjs
```

### 4. Run offline unit tests

```bash
pytest -q
```

## Files

- `mistral_battle_agent.py` — End-to-end MCP client, Mistral generator, static validator, and local match runner.
- `test_mistral_battle_agent.py` — Offline `pytest` suite covering MCP JSON/SSE parsing, JS extraction, controller validation, and dry-run CLI execution.
- `requirements.txt` — Optional Python dependencies (`mistralai`, `pytest`).
- `.env.example` — Environment variable template.
