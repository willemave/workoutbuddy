#!/usr/bin/env python3
"""Publish a prepared immutable R2 release, verify public reads, then pin the app."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from ios_release import ROOT, all_release_files, compressed_objects, check_file, encoded, validate_manifest


def verify_public(item: dict) -> None:
    request = urllib.request.Request(item['url'], headers={'Cache-Control': 'no-cache', 'User-Agent': 'WorkoutBuddy-Release/1.0'})
    with urllib.request.urlopen(request, timeout=300) as response:
        if response.status != 200 or urllib.parse.urlsplit(response.url).scheme != 'https':
            raise ValueError('Invalid public response')
        sha, size, prefix = hashlib.sha256(), 0, b''
        while chunk := response.read(1024 * 1024):
            if not prefix:
                prefix = chunk[:32]
            size += len(chunk)
            if size > item['bytes']:
                raise ValueError('Public object exceeds expected size')
            sha.update(chunk)
    if size != item['bytes'] or sha.hexdigest() != item['sha256']:
        raise ValueError(f"Public object failed integrity: {item['key']}")
    if item['bytes'] > 8 * 1024 * 1024:
        request = urllib.request.Request(item['url'], headers={'Range': 'bytes=0-31', 'Accept-Encoding': 'identity', 'User-Agent': 'WorkoutBuddy-Release/1.0'})
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f"bytes 0-31/{item['bytes']}" or response.read(33) != prefix:
                raise ValueError('Public asset host must support exact byte ranges for resumable downloads')


def put_immutable(client, bucket: str, item: dict) -> None:
    path = Path(item['path'])
    if not check_file(path, item):
        raise ValueError('Staged artifact changed; prepare the release again')
    try:
        head = client.head_object(Bucket=bucket, Key=item['key'])
    except client.exceptions.ClientError as error:
        if error.response['ResponseMetadata']['HTTPStatusCode'] != 404:
            raise
    else:
        if head['ContentLength'] != item['bytes'] or head.get('Metadata', {}).get('sha256') != item['sha256']:
            raise ValueError(f"Existing immutable key does not match: {item['key']}")
        return
    content_type = 'application/json' if path.suffix == '.json' else 'application/octet-stream'
    # Current weights are 625 MB, safely within R2's single-PUT 5 GiB limit.
    if item['bytes'] > 5 * 1024**3:
        raise ValueError('Artifact needs conditional multipart publishing')
    try:
        with path.open('rb') as stream:
            client.put_object(Bucket=bucket, Key=item['key'], Body=stream,
                              ContentLength=item['bytes'], ContentType=content_type,
                              CacheControl='public, max-age=31536000, immutable',
                              Metadata={'sha256': item['sha256']}, IfNoneMatch='*')
    except client.exceptions.ClientError as error:
        if error.response['ResponseMetadata']['HTTPStatusCode'] != 412:
            raise
        # Concurrent publisher won. Never overwrite; public integrity verification follows.


def publish(plan_path: Path, pin_path: Path, client, bucket: str, verify=verify_public) -> dict:
    plan = json.loads(plan_path.read_text())
    # Validate the complete plan before the first external write.
    manifest = plan['manifest']
    if not check_file(Path(manifest['path']), manifest):
        raise ValueError('Staged manifest changed')
    release = validate_manifest(Path(manifest['path']).read_bytes(), plan['pin'])
    expected = [*all_release_files(release), *compressed_objects(release)]
    actual = plan['objects']
    if len(actual) != len(expected):
        raise ValueError('Incomplete publication plan')
    by_url = {o['url']: o for o in actual}
    origin = urllib.parse.urlsplit(plan['pin']['url'])
    if origin.scheme != 'https' or origin.username or origin.password or origin.query or origin.fragment:
        raise ValueError('Invalid public release origin')
    if plan['pin']['sha256'] != manifest['sha256'] or plan['pin']['url'] != manifest['url'] or plan['pin']['bytes'] != manifest['bytes']:
        raise ValueError('Pin does not match release manifest')
    for entry in [*expected, manifest]:
        item = manifest if entry is manifest else by_url.get(entry['url'])
        if not item or any(item[k] != entry[k] for k in ('url', 'sha256', 'bytes')):
            raise ValueError('Manifest and publication plan disagree')
        parsed = urllib.parse.urlsplit(item['url'])
        if parsed.scheme != 'https' or parsed.netloc != origin.netloc or parsed.query or parsed.fragment or parsed.path != '/' + item['key']:
            raise ValueError('Object URL is outside the release origin/key')
        expected_key = (f"ios/releases/{item['sha256']}/manifest.json" if entry is manifest
                        else f"ios/artifacts/{item['sha256']}/{entry['name']}")
        if item['key'] != expected_key or not check_file(Path(item['path']), item):
            raise ValueError('Invalid content-addressed object')
    # Never publish an observable manifest until every referenced object is accessible.
    for item in actual:
        print(f"Publishing {item['key']}", flush=True)
        put_immutable(client, bucket, item)
        verify(item)
    put_immutable(client, bucket, manifest)
    verify(manifest)
    if release['schemaVersion'] == 2:
        return plan['pin']  # Never overwrite the offline v1 bootstrap.
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = pin_path.with_suffix('.json.tmp')
    temporary.write_bytes(encoded(plan['pin']))
    # Bundle the exact root bytes too: startup does not need to fetch a fixed manifest.
    bundled = pin_path.with_name('release_manifest.json')
    staged = bundled.with_suffix('.json.tmp')
    staged.write_bytes(Path(manifest['path']).read_bytes())
    staged.replace(bundled)
    temporary.replace(pin_path)
    return plan['pin']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / '.cache/workoutbuddy/ios-release/publication.json')
    parser.add_argument('--pin', type=Path, default=ROOT / 'ios/WorkoutBuddy/Resources/release_pin.json')
    parser.add_argument('--bucket', default=os.getenv('WORKOUTBUDDY_R2_BUCKET'))
    parser.add_argument('--endpoint', default=os.getenv('WORKOUTBUDDY_R2_ENDPOINT'))
    parser.add_argument('--profile', default=os.getenv('AWS_PROFILE'))
    parser.add_argument('--signed-pointer', type=Path)
    parser.add_argument('--public-key')
    parser.add_argument('--previous-public-key')
    args = parser.parse_args()
    if args.signed_pointer and not args.public_key:
        parser.error('--signed-pointer requires --public-key')
    if not args.bucket or not args.endpoint:
        parser.error('Set WORKOUTBUDDY_R2_BUCKET and WORKOUTBUDDY_R2_ENDPOINT (HTTPS S3 endpoint)')
    endpoint = urllib.parse.urlsplit(args.endpoint)
    if endpoint.scheme != 'https' or not endpoint.hostname or not endpoint.hostname.endswith('.r2.cloudflarestorage.com') or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or endpoint.path not in ('', '/'):
        parser.error('Use an HTTPS Cloudflare R2 S3 API endpoint')
    import boto3
    from botocore.config import Config
    client = boto3.Session(profile_name=args.profile).client('s3', endpoint_url=args.endpoint, region_name='auto',
        config=Config(signature_version='s3v4', retries={'max_attempts': 4, 'mode': 'standard'},
                      read_timeout=300, request_checksum_calculation='when_required', response_checksum_validation='when_required'))
    if args.signed_pointer:
        from workout_channel import publish_pointer, verify_pointer
        signed = args.signed_pointer.read_bytes()
        pointer = verify_pointer(signed, args.public_key)
        if pointer['pin'] != json.loads(args.plan.read_text())['pin']:
            raise ValueError('Signed release differs from publication plan')
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(['swift', 'run', '--package-path', ROOT / 'ios/WorkoutCore',
                            'AssetReleaseCheck', args.plan, directory], check=True)
    pin = publish(args.plan, args.pin, client, args.bucket)
    if args.signed_pointer:
        if pointer['pin'] != pin:
            raise ValueError('Publication changed')
        publish_pointer(client, args.bucket, signed, args.public_key, args.previous_public_key)
    print(json.dumps(pin, indent=2))


if __name__ == '__main__':
    main()
