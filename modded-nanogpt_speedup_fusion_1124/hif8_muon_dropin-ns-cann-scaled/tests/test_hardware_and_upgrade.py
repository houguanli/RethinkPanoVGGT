"""Control-only architecture and managed upgrade checks; no numerical evidence."""

import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from hif8_muon_dropin.hardware import build_target, target_from_name
from hif8_muon_dropin.install import deploy, restore
from hif8_muon_dropin.build import _checked_library

ROOT = Path(__file__).resolve().parents[1]


class HardwareAndUpgradeTests(unittest.TestCase):
    def test_profiles_are_distinct_and_unknown_fails(self):
        self.assertEqual(target_from_name("Ascend950PR_957b"), "a5pr")
        for name in ("Ascend950", "Ascend950_9581", "Ascend950DT_9584"):
            self.assertEqual(target_from_name(name), "a5")
        with self.assertRaises(ValueError):
            target_from_name("Ascend910B")
        report = types.SimpleNamespace(stdout="| 1 | Ascend950PR | OK |\n| 2 | Ascend950 | OK |\n")
        with patch("subprocess.run", return_value=report):
            with self.assertRaises(RuntimeError):
                build_target("auto")
            self.assertEqual(build_target("a5"), "a5")

    def test_known_deployment_upgrades_and_keeps_original_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "muon.py"
            backup = Path(directory) / "original.bak"
            original = (ROOT / "upstream/moun_companding_complete.py").read_bytes()
            backup.write_bytes(original)
            old_deployment = b"class Muon: pass\n# previous managed version\n"
            target.write_bytes(old_deployment)
            sha = lambda data: hashlib.sha256(data).hexdigest()
            record = {"backup": str(backup), "original_sha256": sha(original),
                      "replacement_sha256": sha(old_deployment), "original_mode": 0o644}
            target.with_name(target.name + ".hif8_dropin.json").write_text(json.dumps(record))
            result = deploy(target)
            self.assertEqual(result["backup"], str(backup))
            self.assertEqual(backup.read_bytes(), original)
            self.assertIn(sha(old_deployment), result["accepted_replacements"])
            restore(target)
            self.assertEqual(target.read_bytes(), original)

    def test_cache_rejects_another_chip_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "build_manifest.json").write_text(json.dumps({"identity": {"target": "a5pr"}}))
            with self.assertRaises(RuntimeError):
                _checked_library(root, {"target": "a5"})


if __name__ == "__main__":
    unittest.main()
