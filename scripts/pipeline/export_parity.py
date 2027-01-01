"""Integration test with a real pinned checkpoint, run under the export extra."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import run_weekly_pipeline as pipeline


class ExportParity(unittest.TestCase):
    def test_export(self):
        from corpus import REV

        weights = pipeline.ROOT / ".cache/workoutbuddy/qwen2b-trial/search/bge/weights" / REV
        with tempfile.TemporaryDirectory() as tmp:
            manifests = []
            for name, flags in [("full", []), ("fast", ["--skip-coreml"])]:
                output = Path(tmp) / name
                subprocess.run(
                    [
                        sys.executable,
                        pipeline.__file__,
                        "rebuild-catalog",
                        "--weights",
                        weights,
                        "--output",
                        output,
                        *flags,
                    ],
                    check=True,
                )
                manifest = json.loads((output / "WeeklyCatalog/manifest.json").read_text())
                # Core ML conversion embeds converter metadata. Compare weights and all catalog bytes.
                manifest["modelFiles"].pop("Data/com.apple.CoreML/model.mlmodel")
                manifests.append(manifest)
            self.assertEqual(*manifests)
            pinned = pipeline.ROOT / "ios/WeeklyAssets/WeeklyCatalog/manifest.json"
            self.assertEqual((output / "WeeklyCatalog/manifest.json").read_bytes(), pinned.read_bytes())


if __name__ == "__main__":
    unittest.main()
