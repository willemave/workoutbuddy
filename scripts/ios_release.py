#!/usr/bin/env python3
"""Prepare immutable iOS assets. Publication is explicit in publish_ios_release.py."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = 'https://workoutbuddy-images.willemsavenue.com'


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '\n').encode()


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        sha = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
        return sha.hexdigest()


def safe_name(name: str) -> bool:
    return bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)) and '..' not in name


def check_file(path: Path, item: dict) -> bool:
    return path.is_file() and path.stat().st_size == item['bytes'] and digest(path) == item['sha256']


ADAPTER = {'head.json', 'adapter_config.json', 'adapters.safetensors'}
GROUPS = {
    'searchAdapter': ADAPTER, 'scoreAdapter': ADAPTER,
    'weeklyCatalog': {'manifest.json','exercise.json','source.json','exercise.bin','source.bin',
                      'config.json','tokenizer.json','tokenizer_config.json'},
    'motions': {'MotionsPack.bin'},
}


def extras(release):
    for group, names in GROUPS.items():
        if group not in release:
            continue
        files = release[group]
        actual = {f['name'] for f in files}
        if group == 'motions' and 'Athlete.bin' in actual:
            names = names | {'Athlete.bin'}
        if (release['schemaVersion'] != 2 or len(files) != len(names) or actual != names
                or any(f['bytes'] > 64 << 20 for f in files)):
            raise ValueError(f'Invalid content group {group}')
        yield from files


BGE_RELATIVE_FILES = {
    'Manifest.json': 'Manifest.json',
    'model.mlmodel': 'Data/com.apple.CoreML/model.mlmodel',
    'weight.bin': 'Data/com.apple.CoreML/weights/weight.bin',
}


def compress_raw_deflate(data: bytes) -> bytes:
    compressor = zlib.compressobj(level=6, wbits=-15)
    return compressor.compress(data) + compressor.flush()


def all_release_files(release: dict) -> list[dict]:
    files = [release['database'], release['rules'], *release['model']['files']]
    if 'bgeModel' in release:
        files.extend(release['bgeModel']['files'])
    files.extend(extras(release))
    return files


def compressed_objects(release: dict) -> list[dict]:
    out = []
    for entry in all_release_files(release):
        comp = entry.get('compressed')
        if comp:
            out.append({
                'name': f"{entry['name']}.zlib",
                'url': comp['url'],
                'sha256': comp['sha256'],
                'bytes': comp['bytes'],
            })
    return out


def validate_manifest(data: bytes, pin: dict) -> dict:
    if pin['schemaVersion'] not in (1, 2) or len(data) != pin['bytes'] or hashlib.sha256(data).hexdigest() != pin['sha256']:
        raise ValueError('Release pin does not match bundled manifest')
    origin = urllib.parse.urlsplit(pin['url'])
    if not re.fullmatch('[0-9a-f]{64}', pin['sha256']) or origin.scheme != 'https' or not origin.hostname or origin.username or origin.password or origin.query or origin.fragment or origin.path != f"/ios/releases/{pin['sha256']}/manifest.json":
        raise ValueError('Invalid release URL')
    release = json.loads(data)
    catalog, model = release['catalog'], release['model']
    if release['schemaVersion'] != pin['schemaVersion'] or catalog['schemaVersion'] != 1 or catalog['exerciseCount'] <= 0 or catalog['eligibleCount'] <= 0:
        raise ValueError('Unsupported release schema')
    if release['database']['name'] != 'exercise_catalog.sqlite' or release['rules']['name'] != 'generation_rules.json' or release['database']['sha256'] != catalog['catalogSHA256'] or release['rules']['sha256'] != catalog['rulesSHA256']:
        raise ValueError('Incoherent catalog and rule hashes')
    names = [f['name'] for f in model['files']]
    if not re.fullmatch('[0-9a-f]{40}', model['revision']) or len(names) != len(set(names)) or not 0 < len(names) < 100 or not {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'LICENSE'}.issubset(names) or not any(n.endswith('.safetensors') for n in names):
        raise ValueError('Incomplete model')
    identity = {'id': model['id'], 'revision': model['revision'],
                'files': [{k: f[k] for k in ('name', 'sha256', 'bytes')} for f in sorted(model['files'], key=lambda f: f['name'])]}
    if hashlib.sha256(encoded(identity)).hexdigest() != model['digest']:
        raise ValueError('Model set digest mismatch')
    if 'bgeModel' in release:
        bge = release['bgeModel']
        bge_names = [f['name'] for f in bge['files']]
        if (not re.fullmatch('[0-9a-f]{40}', bge['revision'])
                or not re.fullmatch('[0-9a-f]{64}', bge['checkpoint'])
                or set(bge_names) != set(BGE_RELATIVE_FILES) or len(bge_names) != 3):
            raise ValueError('Incomplete BGE model')
        bge_identity = {'revision': bge['revision'], 'checkpoint': bge['checkpoint'],
                        'files': [{k: f[k] for k in ('name', 'sha256', 'bytes')} for f in sorted(bge['files'], key=lambda f: f['name'])]}
        if hashlib.sha256(encoded(bge_identity)).hexdigest() != bge['digest']:
            raise ValueError('BGE model set digest mismatch')
    for entry in all_release_files(release):
        url = urllib.parse.urlsplit(entry['url'])
        if not safe_name(entry['name']) or not re.fullmatch('[0-9a-f]{64}', entry['sha256']) or not 0 < entry['bytes'] <= 5 * 1024**3 or url.scheme != 'https' or url.netloc != origin.netloc or url.username or url.password or url.query or url.fragment or url.path != f"/ios/artifacts/{entry['sha256']}/{entry['name']}":
            raise ValueError('Unsafe release artifact URL or metadata')
        if 'compressed' in entry:
            comp = entry['compressed']
            comp_url = urllib.parse.urlsplit(comp['url'])
            if (comp.get('encoding') != 'zlib'
                    or not re.fullmatch('[0-9a-f]{64}', comp['sha256'])
                    or not 0 < comp['bytes'] < entry['bytes']
                    or comp_url.scheme != 'https' or comp_url.netloc != origin.netloc
                    or comp_url.username or comp_url.password or comp_url.query or comp_url.fragment
                    or comp_url.path != f"/ios/artifacts/{comp['sha256']}/{entry['name']}.zlib"):
                raise ValueError('Unsafe compressed release artifact URL or metadata')
    return release


def prepare(output: Path, model_source: Path, model_cache: Path | None = None,
            base: str = DEFAULT_BASE, groups=(), base_plan=None) -> dict:
    base = base.rstrip('/')
    url = urllib.parse.urlsplit(base)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment or url.path:
        raise ValueError('Public base must be a plain HTTPS origin')
    output.mkdir(parents=True, exist_ok=True)
    catalog_dir = output / 'catalog'
    from export_ios_catalog import export
    if groups:
        if not base_plan:
            raise ValueError('Pass --base-plan for the pinned v1 database and rules')
        plan = json.loads(base_plan.read_text())
        raw = (ROOT / 'ios/WorkoutBuddy/Resources/release_manifest.json').read_bytes()
        original = validate_manifest(raw, plan['pin'])
        catalog = original['catalog']
        catalog_dir.mkdir(exist_ok=True)
        for entry in (original['database'], original['rules']):
            obj = next(x for x in plan['objects'] if x['url'] == entry['url'])
            if not check_file(Path(obj['path']), entry):
                raise ValueError('Pinned catalog input changed')
            shutil.copyfile(obj['path'], catalog_dir / entry['name'])
    else:
        catalog = export(catalog_dir)
    source = json.loads(model_source.read_text())
    if not re.fullmatch('[0-9a-f]{40}', source['revision']):
        raise ValueError('Model must pin an immutable upstream revision')
    names = [f['name'] for f in source['files']]
    if len(names) != len(set(names)) or not all(safe_name(n) for n in names):
        raise ValueError('Unsafe or duplicate model filenames')
    if not {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'}.issubset(names) or not any(n.endswith('.safetensors') for n in names):
        raise ValueError('Incomplete model file set')
    objects = []

    def stage(path: Path, name: str, compress: bool = True) -> dict:
        sha = digest(path)
        key = f'ios/artifacts/{sha}/{name}'
        target = output / 'objects' / key
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or digest(target) != sha:
            shutil.copyfile(path, target)
        raw_size = path.stat().st_size
        entry = {'name': name, 'url': f'{base}/{key}', 'sha256': sha, 'bytes': raw_size}
        objects.append({'key': key, 'path': str(target.resolve()), **entry})
        if compress and not name.endswith('.safetensors') and raw_size >= 8192:
            comp_bytes = compress_raw_deflate(path.read_bytes())
            if len(comp_bytes) <= int(raw_size * 0.95) and raw_size - len(comp_bytes) >= 4096:
                comp_sha = hashlib.sha256(comp_bytes).hexdigest()
                comp_name = f'{name}.zlib'
                comp_key = f'ios/artifacts/{comp_sha}/{comp_name}'
                comp_target = output / 'objects' / comp_key
                comp_target.parent.mkdir(parents=True, exist_ok=True)
                if not comp_target.exists() or digest(comp_target) != comp_sha:
                    comp_target.write_bytes(comp_bytes)
                comp_entry = {'encoding': 'zlib', 'url': f'{base}/{comp_key}',
                              'sha256': comp_sha, 'bytes': len(comp_bytes)}
                entry['compressed'] = comp_entry
                objects.append({'key': comp_key, 'path': str(comp_target.resolve()),
                                'name': comp_name, 'url': comp_entry['url'],
                                'sha256': comp_sha, 'bytes': len(comp_bytes)})
        return entry

    files = []
    for file in sorted(source['files'], key=lambda f: f['name']):
        if not re.fullmatch('[0-9a-f]{64}', file['sha256']) or file['bytes'] <= 0:
            raise ValueError('Invalid model digest or size')
        cached = model_cache / file['name'] if model_cache else output / 'downloads' / file['name']
        if not check_file(cached, file):
            parsed = urllib.parse.urlsplit(file['url'])
            if parsed.scheme != 'https' or parsed.hostname != 'huggingface.co' or f"/resolve/{source['revision']}/" not in parsed.path:
                raise ValueError('Expected pinned Hugging Face source')
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(cached.suffix + '.partial')
            try:
                with urllib.request.urlopen(file['url'], timeout=300) as response, temporary.open('wb') as stream:
                    shutil.copyfileobj(response, stream)
                if not check_file(temporary, file):
                    raise ValueError(f"Source integrity failure: {file['name']}")
                temporary.replace(cached)
            finally:
                temporary.unlink(missing_ok=True)
        files.append(stage(cached, file['name']))
    for name in ('LICENSE', 'NOTICE.txt'):
        files.append(stage(ROOT / 'data/ios/model-license' / name, name))
    files.sort(key=lambda f: f['name'])
    # URLs do not change model identity; catalog-only releases reuse the same model directory.
    identity = {'id': source['id'], 'revision': source['revision'],
                'files': [{k: f[k] for k in ('name', 'sha256', 'bytes')} for f in files]}
    model = {**source, 'files': files, 'digest': hashlib.sha256(encoded(identity)).hexdigest()}
    release = {'schemaVersion': 1, 'catalog': catalog,
               'database': stage(catalog_dir / 'exercise_catalog.sqlite', 'exercise_catalog.sqlite'),
               'rules': stage(catalog_dir / 'generation_rules.json', 'generation_rules.json'),
               'model': model}
    bge_dir = ROOT / 'ios/WeeklyAssets/WorkoutBGE.mlpackage'
    weekly_manifest_path = ROOT / 'ios/WeeklyAssets/WeeklyCatalog/manifest.json'
    if bge_dir.is_dir() and weekly_manifest_path.is_file():
        weekly_meta = json.loads(weekly_manifest_path.read_text())
        bge_files = [stage(bge_dir / rel, leaf) for leaf, rel in sorted(BGE_RELATIVE_FILES.items())]
        bge_identity = {'revision': weekly_meta['revision'], 'checkpoint': weekly_meta['checkpoint'],
                        'files': [{k: f[k] for k in ('name', 'sha256', 'bytes')} for f in bge_files]}
        release['bgeModel'] = {'revision': weekly_meta['revision'],
                               'checkpoint': weekly_meta['checkpoint'],
                               'digest': hashlib.sha256(encoded(bge_identity)).hexdigest(),
                               'files': bge_files}
    if groups:
        if release != original:
            raise ValueError('Content requires the exact pinned model and origin')
        release['schemaVersion'] = 2
        resources = ROOT / 'ios/WorkoutCore/Sources/WorkoutCore/Resources'
        folders = {'weeklyCatalog': ROOT / 'ios/WeeklyAssets/WeeklyCatalog',
                   'searchAdapter': resources / 'Weekly', 'scoreAdapter': resources / 'Weekly/Score',
                   'motions': resources}
        for group in sorted(set(groups)):
            release[group] = [stage(folders[group] / name, name) for name in sorted(GROUPS[group])]
        if 'motions' in groups:
            release['motions'].append(stage(ROOT / 'ios/WorkoutBuddy/Resources/Athlete.bin', 'Athlete.bin'))
    data = encoded(release)
    release_sha = hashlib.sha256(data).hexdigest()
    key = f'ios/releases/{release_sha}/manifest.json'
    target = output / 'objects' / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    pin = {'schemaVersion': release['schemaVersion'], 'url': f'{base}/{key}', 'sha256': release_sha, 'bytes': len(data)}
    validate_manifest(data, pin)
    plan = {'pin': pin, 'objects': objects, 'manifest': {'key': key, 'path': str(target.resolve()), **pin}}
    (output / 'publication.json').write_bytes(encoded(plan))
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/workoutbuddy/ios-release')
    parser.add_argument('--model-manifest', type=Path, default=ROOT / 'ios/WorkoutBuddy/Resources/model_manifest.json')
    parser.add_argument('--model-cache', type=Path)
    parser.add_argument('--public-base', default=DEFAULT_BASE)
    parser.add_argument('--base-plan', type=Path)
    parser.add_argument('--group', action='append', choices=GROUPS, default=[])
    args = parser.parse_args()
    plan = prepare(args.output, args.model_manifest, args.model_cache, args.public_base, args.group, args.base_plan)
    print(json.dumps({'release': plan['pin']['sha256'], 'objects': len(plan['objects']),
                      'bytes': sum(o['bytes'] for o in plan['objects']), 'plan': str(args.output / 'publication.json')}, indent=2))
