"""Offline unit tests for mistral_battle_agent.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mistral_battle_agent as mod  # noqa: E402


def test_parse_mcp_payload_supports_json_and_sse() -> None:
    raw_json = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": []}})
    assert mod.parse_mcp_payload(raw_json)["result"]["tools"] == []

    sse = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
    assert mod.parse_mcp_payload(sse)["result"]["ok"] is True

    with pytest.raises(ValueError):
        mod.parse_mcp_payload("   ")


def test_extract_javascript_code_from_markdown_fence() -> None:
    fenced = "Here is the bot:\n```javascript\nexport default { hello() {}, tick() { return {}; } };\n```"
    assert mod.extract_javascript_code(fenced).startswith("export default")
    assert mod.extract_javascript_code("const x = 1;") == "const x = 1;"


def test_validate_controller_accepts_clean_and_rejects_broken() -> None:
    valid_js = "\n".join(
        [
            "export default {",
            "  hello(h) {",
            "    this.rules = h.rules;",
            "  },",
            "  tick(obs) {",
            "    const orders = {};",
            "    for (const u of obs.units || []) {",
            "      orders[u.id] = { stop: true };",
            "    }",
            "    return orders;",
            "  },",
            "};",
        ]
    )
    assert mod.validate_controller(valid_js) == []

    bad_js = "const secret = process.env.MISTRAL_API_KEY;\n"
    issues = mod.validate_controller(bad_js)
    assert len(issues) >= 3
    assert any("process.env" in item for item in issues)


def test_build_mistral_messages_embeds_context() -> None:
    msgs = mod.build_mistral_messages("export default {};", "API_SPEC", "Focus fire")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "Focus fire" in msgs[1]["content"]
    assert "API_SPEC" in msgs[1]["content"]


def test_main_dry_run_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_starter = "\n".join(
        [
            "export default {",
            "  hello(h) { this.map = h.map; },",
            "  tick(obs) {",
            "    const out = {};",
            "    for (const u of obs.units || []) {",
            "      out[u.id] = {};",
            "    }",
            "    return out;",
            "  },",
            "};",
        ]
    )
    monkeypatch.setattr(
        mod,
        "fetch_arena_context",
        lambda: {"tool_names": ["get_starter", "controller_api"], "starter_code": fake_starter, "api_docs_excerpt": "ok"},
    )
    out_file = tmp_path / "bot.mjs"
    rc = mod.main(["--dry-run", "--seeds", "0", "--out", str(out_file)])
    assert rc == 0
    assert out_file.exists()
    assert "hello(h)" in out_file.read_text(encoding="utf-8")
