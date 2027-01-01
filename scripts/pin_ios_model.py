#!/usr/bin/env python3
"""Pin a public Hugging Face MLX model and its complete local tokenizer assets.

Metadata and small config files are fetched here; weights are downloaded by the app.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pin(repo: str, revision: str, output: Path) -> dict:
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Use an owner/model name and a full immutable 40-character revision')
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=30) as response:
        metadata = json.load(response)
    if metadata['sha'] != revision:
        raise ValueError('Revision mismatch')
    files = []
    for item in metadata['siblings']:
        name = item['rfilename']
        if not name.endswith(('.json', '.safetensors', '.txt', '.jinja')):
            continue
        if '/' in name or name.startswith('.'):
            raise ValueError(f'Unexpected nested or hidden model file: {name}')
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
        digest = item.get('lfs', {}).get('sha256')
        if not digest:
            with urllib.request.urlopen(url, timeout=30) as response:
                digest = hashlib.sha256(response.read()).hexdigest()
        files.append({'name': name, 'url': url, 'sha256': digest, 'bytes': item['size']})
    names = {item['name'] for item in files}
    if not {'config.json', 'tokenizer.json', 'tokenizer_config.json'}.issubset(names):
        raise ValueError('Missing model/tokenizer configuration')
    if not any(name.endswith('.safetensors') for name in names):
        raise ValueError('Missing model weights')
    manifest = {'id': repo, 'revision': revision, 'files': files}
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'ios/WorkoutBuddy/Resources/model_manifest.json')
    args = parser.parse_args()
    manifest = pin(args.repo, args.revision, args.output)
    print(json.dumps({'id': manifest['id'], 'revision': manifest['revision'], 'bytes': sum(file['bytes'] for file in manifest['files'])}, indent=2))
