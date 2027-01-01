import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import check_stale


class CookbookScanTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "mistral"
        self.archive = self.root / "deprecated_cookbooks"
        self.archived = self.archive / "fine_tune" / "example.py"
        self.active = self.root / "fine_tune" / "example.py"
        for path in (self.archived, self.active):
            path.parent.mkdir(parents=True)
            path.write_text("client.fine_tuning.jobs.create()\n", encoding="utf-8")

    def test_scan_skips_archive_but_flags_the_same_call_in_active_code(self):
        with patch.object(check_stale, "scan_file", wraps=check_stale.scan_file) as scan_file:
            results = check_stale.scan_directory(self.root, {}, False, None, {})

        scan_file.assert_called_once_with(self.active, {}, False, None, {})
        self.assertEqual([result["path"] for result in results], [str(self.active)])
        self.assertEqual(results[0]["issues"][0]["type"], "deprecated_api")

    def test_archive_can_still_be_scanned_explicitly(self):
        results = check_stale.scan_directory(self.archive, {}, False, None, {})
        self.assertEqual([result["path"] for result in results], [str(self.archived)])
