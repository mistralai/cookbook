"""Offline regression tests for the rendered OCR examples."""

import base64
import json
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_handwritten_sample_and_notebook_output_are_png():
    sample = (HERE / "samples" / "handwritten_sample.png").read_bytes()
    notebook = json.loads((HERE / "handwriting_signature.ipynb").read_text(encoding="utf-8"))
    sample_cell = next(
        cell for cell in notebook["cells"]
        if "display(Image(filename=str(IMAGE_PATH)))" in "".join(cell["source"])
        and "handwritten_sample.png" in "".join(cell["source"])
    )
    output = sample_cell["outputs"][0]["data"]["image/png"]
    assert sample.startswith(PNG_SIGNATURE)
    assert base64.b64decode("".join(output), validate=True) == sample


def test_saved_10q_preview_has_no_unresolved_table_links():
    notebook = json.loads((HERE / "nvidia_10q_ocr4_analysis.ipynb").read_text(encoding="utf-8"))
    preview = next(
        "".join(output["data"]["text/markdown"])
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        if "Page 1 — Markdown Preview" in "".join(output.get("data", {}).get("text/markdown", []))
    )
    assert "tbl-0.md" in preview
    assert "](tbl-0.md)" not in preview


def test_inline_ocr_markdown_table_preserves_page_text_and_unrelated_links():
    from ocr4_utils import inline_ocr_markdown_tables

    table = "| Symbol | Exchange |\n| --- | --- |\n| EXAM | Example exchange |"
    page = "Before\n\n[tbl-0.md](tbl-0.md)\n\n[Reference](source.md)"
    assert inline_ocr_markdown_tables(page, [{"id": "tbl-0.md", "content": table}]) == (
        f"Before\n\n{table}\n\n[Reference](source.md)"
    )


@pytest.mark.parametrize("tables", [None, [], [{"id": "tbl-0.md", "content": " "}]], ids=["null", "empty", "blank-content"])
def test_missing_ocr_markdown_table_becomes_a_readable_reference(tables):
    from ocr4_utils import inline_ocr_markdown_tables

    assert inline_ocr_markdown_tables("[tbl-0.md](tbl-0.md)", tables) == (
        "`tbl-0.md` *(table returned separately by OCR)*"
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_notebook_preview_resolves_table_reference_crossing_cutoff(newline):
    from ocr4_utils import inline_ocr_markdown_tables

    notebook = json.loads((HERE / "nvidia_10q_ocr4_analysis.ipynb").read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "Rendered markdown preview: first 1 500 characters" in "".join(cell["source"])
    )
    before = "A" * 1491
    table = "| Symbol |\n| --- |\n| EXAM |"
    page = {"markdown": f"{before}{newline}{newline}[tbl-0.md](tbl-0.md){newline}{newline}Later text",
            "tables": [{"id": "tbl-0.md", "content": table}]}
    rendered = []
    exec(source, {
        "pages": [page],
        "inline_ocr_markdown_tables": inline_ocr_markdown_tables,
        "display": rendered.append,
        "Markdown": str,
    })

    assert rendered == [f"### Page 1 — Markdown Preview\n\n{before}{newline}{newline}{table}\n\n*(truncated)*"]


def test_preview_does_not_expand_table_after_cutoff():
    from ocr4_utils import inline_ocr_markdown_tables

    intro = "Intro\n"
    page = f"{intro}[tbl-0.md](tbl-0.md)"
    tables = [{"id": "tbl-0.md", "content": "| Table |"}]
    assert inline_ocr_markdown_tables(page, tables, preview_chars=len(intro)) == intro


def test_preview_does_not_turn_partial_inline_reference_into_standalone_table():
    from ocr4_utils import inline_ocr_markdown_tables

    reference = "[tbl-0.md](tbl-0.md)"
    page = f"{reference} and more text"
    tables = [{"id": "tbl-0.md", "content": "| Table |"}]
    assert inline_ocr_markdown_tables(page, tables, preview_chars=len(reference)) == reference
