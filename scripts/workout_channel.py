"""Offline signing helper. The R2 publisher only needs the public key."""

import argparse
import base64
import json
import re
from pathlib import Path

from ios_release import DEFAULT_BASE, ROOT, digest, encoded, validate_manifest

CHANNEL = "ios/channels/v2/latest.json"
BASE = ROOT / "ios/WorkoutBuddy/Resources/release_manifest.json"


def sign(plan, sequence, signer):
    pin = plan["pin"]
    manifest = validate_manifest(Path(plan["manifest"]["path"]).read_bytes(), pin)
    base = BASE.read_bytes()
    original = json.loads(base)
    if any(
        manifest[k] != original[k] for k in ("catalog", "rules", "database", "model")
    ):
        raise ValueError("A content release must reuse the pinned base")
    payload = encoded(dict(pin=pin, sequence=sequence, base=digest(BASE)))
    envelope = encoded(
        dict(
            payload=base64.b64encode(payload).decode(),
            signature=base64.b64encode(signer.sign(payload)).decode(),
        )
    )
    verify_pointer(envelope, base64.b64encode(signer.public_key().public_bytes_raw()))
    return envelope


def verify_pointer(data, key, *, check_base=True):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if len(data) > 8192:
        raise ValueError("Oversized content pointer")
    envelope = json.loads(data)
    payload = base64.b64decode(envelope["payload"], validate=True)
    Ed25519PublicKey.from_public_bytes(base64.b64decode(key, validate=True)).verify(
        base64.b64decode(envelope["signature"], validate=True), payload
    )
    pointer = json.loads(payload)
    pin = pointer["pin"]
    if (
        type(pin["schemaVersion"]) is not int or pin["schemaVersion"] != 2
        or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])
        or not re.fullmatch("[0-9a-f]{64}", pointer["base"])
        or type(pin["bytes"]) is not int or not 0 < pin["bytes"] < 1_000_000
        or (check_base and pointer["base"] != digest(BASE))
        or type(pointer["sequence"]) is not int
        or not 0 < pointer["sequence"] < 2**63
        or pin["url"] != f"{DEFAULT_BASE}/ios/releases/{pin['sha256']}/manifest.json"
    ):
        raise ValueError("Invalid content pointer")
    return pointer


def publish_pointer(client, bucket, data, key, previous_key=None):
    pointer = verify_pointer(data, key)
    try:
        previous = client.get_object(Bucket=bucket, Key=CHANNEL)
    except client.exceptions.NoSuchKey:
        condition = {"IfNoneMatch": "*"}
    else:
        from cryptography.exceptions import InvalidSignature

        current = previous["Body"].read(8193)
        try:
            old = verify_pointer(current, key, check_base=False)
            if old == pointer:
                return
        except InvalidSignature:
            if not previous_key:
                raise
            old = verify_pointer(current, previous_key, check_base=False)
        if old != pointer and old["sequence"] >= pointer["sequence"]:
            raise ValueError("Publish a newer sequence")
        condition = {"IfMatch": previous["ETag"]}
    client.put_object(
        Bucket=bucket,
        Key=CHANNEL,
        Body=data,
        CacheControl="no-store",
        ContentType="application/json",
        **condition,
    )


if __name__ == "__main__":
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sequence", required=True, type=int)
    args = parser.parse_args()
    # Only on an offline host. No key material in argv, logs or publication plan.
    signer = Ed25519PrivateKey.from_private_bytes(sys.stdin.buffer.read(33))
    sys.stdout.buffer.write(
        sign(json.loads(args.plan.read_text()), args.sequence, signer)
    )
