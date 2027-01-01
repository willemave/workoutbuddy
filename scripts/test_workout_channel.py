"""Run with uv run --with cryptography scripts/test_workout_channel.py."""

import base64
import json
import tempfile
import os
import subprocess
import unittest
from io import BytesIO
from unittest.mock import Mock
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ios_release import DEFAULT_BASE, ROOT, digest, encoded
from workout_channel import BASE, sign, verify_pointer, publish_pointer


class ChannelTests(unittest.TestCase):
    def test_ephemeral_roundtrip(self):
        signer = Ed25519PrivateKey.generate()
        public = base64.b64encode(signer.public_key().public_bytes_raw())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_bytes(
                encoded(dict(json.loads(BASE.read_text()), schemaVersion=2))
            )
            sha = digest(path)
            pin = dict(
                schemaVersion=2,
                sha256=sha,
                bytes=path.stat().st_size,
                url=f"{DEFAULT_BASE}/ios/releases/{sha}/manifest.json",
            )
            signed = sign(dict(pin=pin, manifest=dict(path=str(path))), 7, signer)
            self.assertEqual(verify_pointer(signed, public)["pin"], pin)
            # Cross-language check in both directions using only synthetic corrections.
            feedback = Path(folder) / "feedback.json"
            subprocess.run(
                [
                    "swift",
                    "test",
                    "--package-path",
                    ROOT / "ios/WorkoutCore",
                    "--filter",
                    "anonymousFeedbackContract",
                ],
                check=True,
                env=dict(
                    os.environ,
                    FEEDBACK_FIXTURE=str(feedback),
                    POINTER_FIXTURE=signed.decode(),
                    POINTER_PUBLIC=public.decode(),
                ),
            )
            output = Path(folder) / "prepared"
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--locked",
                    "--project",
                    ROOT / "scripts/pipeline",
                    ROOT / "scripts/pipeline/run_weekly_pipeline.py",
                    "retrain",
                    "--feedback",
                    feedback,
                    "--prepare-only",
                    "--output",
                    output,
                ],
                check=True,
            )
            inputs = json.loads((output / "data/inputs.json").read_text())
            self.assertEqual(inputs["corrections"], 2)
            self.assertEqual(inputs["feedback_sha256"], digest(feedback))
            previous = Ed25519PrivateKey.generate()
            old_key = base64.b64encode(previous.public_key().public_bytes_raw())
            payload = encoded(dict(pin=pin, sequence=6, base="f" * 64))
            old = encoded(
                dict(
                    payload=base64.b64encode(payload).decode(),
                    signature=base64.b64encode(previous.sign(payload)).decode(),
                )
            )
            client = Mock()
            client.get_object.return_value = {"Body": BytesIO(old), "ETag": "prior"}
            publish_pointer(client, "test", signed, public, old_key)
            self.assertEqual(client.put_object.call_args.kwargs["IfMatch"], "prior")
            client.get_object.return_value = {"Body": BytesIO(signed), "ETag": "new"}
            publish_pointer(client, "test", signed, public)
            client.put_object.assert_called_once()
            client.get_object.return_value = {"Body": BytesIO(signed), "ETag": "new"}
            publish_pointer(client, "test", signed, public, old_key)
            client.put_object.assert_called_once()
            rotated = sign(dict(pin=pin, manifest=dict(path=str(path))), 7, previous)
            client.get_object.return_value = {"Body": BytesIO(signed), "ETag": "new"}
            publish_pointer(client, "test", rotated, old_key, public)
            self.assertEqual(client.put_object.call_args.kwargs["Body"], rotated)
            with self.assertRaises(ValueError):
                verify_pointer(signed.ljust(8193), public)
            for change in ({"bytes": True}, {"bytes": 1000000}, {"sha256": "g"*64,
                    "url": f"{DEFAULT_BASE}/ios/releases/{'g'*64}/manifest.json"}):
                payload = encoded(dict(pin=pin | change, sequence=7, base=digest(BASE)))
                invalid = encoded(dict(payload=base64.b64encode(payload).decode(),
                                       signature=base64.b64encode(signer.sign(payload)).decode()))
                with self.assertRaises(ValueError):
                    verify_pointer(invalid, public)
            envelope = json.loads(signed)
            envelope["payload"] = base64.b64encode(b"{}").decode()
            with self.assertRaises(InvalidSignature):
                verify_pointer(encoded(envelope), public)


if __name__ == "__main__":
    unittest.main()
