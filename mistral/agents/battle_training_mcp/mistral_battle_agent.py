#!/usr/bin/env python3
"""Build, validate, and locally benchmark a battle.training Season 3 bot using Mistral AI.

Connects to the live battle.training Streamable HTTP MCP server
(https://api.battle.training/mcp) to discover tools and fetch the Season 3
starter controller + rules, calls Mistral AI (Codestral / Mistral Large) to
synthesize an improved deterministic JavaScript squad controller, runs static
validation checks, and optionally benchmarks the controller locally against
`house-starter` using the official battle.training SDK.

Run without API keys (live MCP + static validation + optional local match):
    python3 mistral_battle_agent.py --dry-run --seeds 1

Run with Mistral AI:
    export MISTRAL_API_KEY="your-key"
    python3 mistral_battle_agent.py --model codestral-latest --seeds 4 --out bot.mjs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MCP_URL = "https://api.battle.training/mcp"
ARENA_SIM_URL = "https://api.battle.training/sdk/arena-sim.mjs"
LOCAL_TEST_URL = "https://api.battle.training/sdk/local-test.mjs"
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_MODEL = "codestral-latest"
USER_AGENT = "mistralai-cookbook/battle-training-mcp"


def parse_mcp_payload(raw_body: str) -> dict[str, Any]:
    """Parse a JSON-RPC response from either application/json or text/event-stream."""
    text = raw_body.strip()
    if not text:
        raise ValueError("Empty MCP response body")
    for line in text.splitlines():
        if line.startswith("data: "):
            data_str = line[6:].strip()
            if data_str:
                return json.loads(data_str)
    return json.loads(text)


def mcp_request(method: str, params: dict[str, Any] | None = None, timeout: int = 20) -> dict[str, Any]:
    """Send a JSON-RPC 2.0 request to the battle.training Streamable HTTP MCP server."""
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    ).encode("utf-8")
    req = urllib.request.Request(
        MCP_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
        parsed = parse_mcp_payload(resp.read().decode("utf-8"))
    if "error" in parsed:
        raise RuntimeError(f"MCP error: {parsed['error']}")
    return parsed.get("result", {})


def extract_text_blocks(tool_result: dict[str, Any]) -> str:
    """Concatenate text content blocks from an MCP tools/call result."""
    blocks = tool_result.get("content", [])
    return "\n".join(
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()


def fetch_arena_context() -> dict[str, Any]:
    """Fetch MCP tool catalog, Season 3 starter controller, and armor API docs."""
    tools_result = mcp_request("tools/list")
    tool_names = [
        tool.get("name", "")
        for tool in tools_result.get("tools", [])
        if isinstance(tool, dict)
    ]

    starter_code = extract_text_blocks(
        mcp_request("tools/call", {"name": "get_starter", "arguments": {}})
    )
    api_docs = extract_text_blocks(
        mcp_request("tools/call", {"name": "controller_api", "arguments": {"theater": "armor"}})
    )
    return {
        "tool_names": tool_names,
        "starter_code": starter_code,
        "api_docs_excerpt": api_docs[:4000],
    }


def extract_javascript_code(model_text: str) -> str:
    """Extract JavaScript source from a fenced markdown block or raw model output."""
    match = re.search(r"```(?:javascript|js|mjs)?\s*\n(.*?)```", model_text, flags=re.DOTALL)
    return (match.group(1) if match else model_text).strip()


def validate_controller(source: str) -> list[str]:
    """Validate structural and determinism constraints of a battle.training JS controller."""
    issues: list[str] = []
    if len(source.splitlines()) < 10:
        issues.append("Controller source is shorter than 10 lines.")
    if not re.search(r"\b(?:export\s+(?:async\s+)?function\s+hello|hello\s*\(|hello\s*[:=])", source):
        issues.append("Missing required `hello` lifecycle handler.")
    if not re.search(r"\b(?:export\s+(?:async\s+)?function\s+tick|tick\s*\(|tick\s*[:=])", source):
        issues.append("Missing required `tick` lifecycle handler.")
    forbidden = ("process.env", "child_process", "require('fs')", 'require("fs")')
    for token in forbidden:
        if token in source:
            issues.append(f"Disallowed host access token found: {token}")
    return issues


def build_mistral_messages(
    starter_code: str,
    api_docs_excerpt: str,
    strategy_goal: str,
) -> list[dict[str, str]]:
    """Construct chat messages for Mistral coding/reasoning models."""
    system_prompt = (
        "You are a senior game-AI engineer writing a deterministic ES module JavaScript "
        "controller for battle.training Season 3 (Combined Arms). "
        "Respond with ONLY valid JavaScript inside a single ```js fenced block. "
        "Keep the `export default { hello(h) { ... }, tick(obs) { ... } }` contract, "
        "respect `h.rules.terrainSpeed[class] > 0` for pathfinding, and avoid external imports."
    )
    user_prompt = (
        f"Tactical objective: {strategy_goal}\n\n"
        f"Season 3 Armor Controller API excerpt:\n{api_docs_excerpt}\n\n"
        f"Baseline starter controller:\n```js\n{starter_code}\n```\n\n"
        "Upgrade target selection (focus-fire low-HP enemies), early flank and centre-hill "
        "control, and terrain-safe routing so the squad reliably defeats house-starter."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_mistral_chat(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    api_url: str = MISTRAL_API_URL,
    timeout: int = 60,
) -> str:
    """Call Mistral AI via the official mistralai SDK when installed, or HTTPS REST fallback."""
    try:
        from mistralai import Mistral

        client = Mistral(api_key=api_key)
        resp = client.chat.complete(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=4096,
        )
        content = resp.choices[0].message.content
        return content if isinstance(content, str) else str(content or "")
    except ImportError:
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 4096,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"] or ""


def run_local_match(
    controller_path: Path,
    *,
    seeds: int = 2,
    opponents: str = "house-starter",
) -> tuple[int, str]:
    """Download the official battle.training SDK to a temp folder and run local-test.mjs."""
    if not shutil.which("node"):
        return -1, "Node.js not found on PATH; skipping local match benchmark."

    with tempfile.TemporaryDirectory(prefix="mistral-bt-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for url, name in ((ARENA_SIM_URL, "arena-sim.mjs"), (LOCAL_TEST_URL, "local-test.mjs")):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:  # nosec B310
                (tmp_dir / name).write_bytes(resp.read())

        bot_file = tmp_dir / "controller.mjs"
        bot_file.write_text(controller_path.read_text(encoding="utf-8"), encoding="utf-8")

        cmd = [
            "node",
            str(tmp_dir / "local-test.mjs"),
            str(bot_file),
            "--rules",
            "s3",
            "--seeds",
            str(seeds),
            "--vs",
            opponents,
        ]
        proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True, timeout=120, check=False)  # nosec B603
        return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and locally benchmark a battle.training Season 3 bot with Mistral AI."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Connect to battle.training MCP and validate starter without calling Mistral API.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MISTRAL_MODEL", DEFAULT_MODEL),
        help="Mistral model ID (default: codestral-latest).",
    )
    parser.add_argument(
        "--strategy",
        default="Coordinated focus-fire, early flank capture, and terrain-safe routing.",
        help="Tactical focus passed to the Mistral prompt.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("generated_controller.mjs"),
        help="Destination path for the generated JavaScript controller.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=2,
        help="Number of seeds for local-test.mjs (0 to skip).",
    )
    parser.add_argument(
        "--vs",
        default="house-starter",
        help="Comma-separated house bots for local-test.mjs.",
    )
    args = parser.parse_args(argv)

    print(f"[1/4] Connecting to battle.training MCP ({MCP_URL})...")
    ctx = fetch_arena_context()
    print(f"      Found {len(ctx['tool_names'])} MCP tools; starter = {len(ctx['starter_code'])} chars.")

    if args.dry_run:
        issues = validate_controller(ctx["starter_code"])
        print(f"[2/4] Dry-run mode: skipped Mistral inference. Validation issues: {issues or 'none'}.")
        args.out.write_text(ctx["starter_code"] + "\n", encoding="utf-8")
        print(f"[3/4] Wrote starter controller snapshot to {args.out}.")
        if args.seeds > 0:
            code, output = run_local_match(args.out, seeds=args.seeds, opponents=args.vs)
            print(f"[4/4] Local benchmark exit={code}:\n{output[:1200]}")
        else:
            print("[4/4] Local benchmark skipped (--seeds 0).")
        return 0 if not issues else 1

    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        print("Error: MISTRAL_API_KEY is not set. Export it or run with --dry-run.", file=sys.stderr)
        return 2

    print(f"[2/4] Generating Season 3 controller with {args.model}...")
    messages = build_mistral_messages(ctx["starter_code"], ctx["api_docs_excerpt"], args.strategy)
    raw_output = call_mistral_chat(messages, api_key=api_key, model=args.model)
    source = extract_javascript_code(raw_output)
    issues = validate_controller(source)
    args.out.write_text(source + "\n", encoding="utf-8")
    print(f"[3/4] Saved controller to {args.out} ({len(source.splitlines())} lines). Issues: {issues or 'none'}.")
    if issues:
        return 1

    if args.seeds > 0:
        print(f"[4/4] Benchmarking locally (--seeds {args.seeds} --vs {args.vs})...")
        code, output = run_local_match(args.out, seeds=args.seeds, opponents=args.vs)
        print(output)
        return 0 if code == 0 else code

    print("[4/4] Done (local benchmark skipped with --seeds 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
