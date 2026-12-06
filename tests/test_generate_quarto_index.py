"""Regression tests for the generated Quarto cookbook index."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import generate_quarto_index as index


class CookbookIndexTest(unittest.TestCase):
    def test_preview_keeps_entries_containing_notebook_or_tools(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            readme = root / "README.md"
            output = root / "cookbooks.qmd"
            (root / "agents.ipynb").write_text("{}", encoding="utf-8")
            (root / "tools.ipynb").write_text("{}", encoding="utf-8")
            readme.write_text(
                "## Main Notebooks\n"
                "| Notebook | Category | Description |\n"
                "| --- | --- | --- |\n"
                "| [Agent Notebook](agents.ipynb) | agents | Learn tool calling |\n"
                "\n"
                "## Third Party Tools\n"
                "| Tools | Category | Party |\n"
                "| --- | --- | --- |\n"
                "| [Agents_Tools.ipynb](tools.ipynb) | agents | Example authors |\n",
                encoding="utf-8",
            )

            with patch.multiple(index, ROOT=root, README=readme, OUTPUT=output):
                index.main()

            page = output.read_text(encoding="utf-8")
            headings = [line for line in page.splitlines() if line.startswith("### ")]
            self.assertEqual(
                headings,
                [
                    "### [Agent Notebook](agents.ipynb)",
                    "### [Agents_Tools.ipynb](tools.ipynb)",
                ],
            )
