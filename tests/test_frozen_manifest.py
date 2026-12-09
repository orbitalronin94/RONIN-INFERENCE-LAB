import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.write_frozen_manifest import main


class FrozenManifestTests(unittest.TestCase):
    def test_manifest_hashes_binary_holdout_and_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            holdout = root / "holdout.jsonl"
            binary = root / "llama-server"
            models = root / "models"
            output = root / "artifacts" / "frozen-manifest.json"
            cache_record = root / "preparation-cache.txt"
            cache_record.write_text("llama_build_cache_hit=false\\ncpu_model=test-cpu\\nisa_hash=abc123\\n", encoding="utf-8")
            models.mkdir()
            holdout.write_bytes(b'{"id":"p1"}\n')
            binary.write_bytes(b"binary")
            (models / "sample.gguf").write_bytes(b"model")
            (models / "ignore.txt").write_text("not a model", encoding="utf-8")

            argv = [
                "write_frozen_manifest.py",
                "--output", str(output),
                "--source-revision", "source-sha",
                "--engine-revision", "engine-sha",
                "--threads", "4",
                "--holdout", str(holdout),
                "--models-dir", str(models),
                "--binary", str(binary),
                "--compiler", "test compiler",
            ]
            fake_cmake = SimpleNamespace(stdout="cmake version 3.30.0\n")
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {"RONIN_CPU_MODEL": "test-cpu", "RONIN_CPU_ISA_HASH": "abc123", "RONIN_CACHE_RECORD": str(cache_record)}), patch(
                "scripts.write_frozen_manifest.subprocess.run", return_value=fake_cmake
            ):
                self.assertEqual(main(), 0)

            manifest = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(manifest["source_revision"], "source-sha")
            self.assertEqual(manifest["engine"]["revision"], "engine-sha")
            self.assertEqual(manifest["threads"], 4)
            self.assertEqual(manifest["runner"]["cpu"], "test-cpu")
            self.assertEqual(manifest["runner"]["cpu_model"], "test-cpu")
            self.assertIn("llama_build_cache_hit=false", manifest["build"]["cache"])
            self.assertEqual(manifest["runner"]["cpu_isa_hash"], "abc123")
            self.assertEqual(manifest["model_count"], 1)
            self.assertEqual(manifest["models"][0]["path"], str(models / "sample.gguf"))
            self.assertEqual(
                manifest["models"][0]["sha256"],
                hashlib.sha256(b"model").hexdigest(),
            )
            self.assertEqual(
                manifest["holdout"]["sha256"],
                hashlib.sha256(holdout.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["engine"]["binary"]["sha256"],
                hashlib.sha256(b"binary").hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
