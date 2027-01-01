"""Release publication never changes the app pin until every public object verifies."""
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ios_release import prepare, encoded
from publish_ios_release import publish
from verify_ios_release import verify


class S3Error(Exception):
    def __init__(self, status):
        self.response = {'ResponseMetadata': {'HTTPStatusCode': status}}


class FakeS3:
    exceptions = types.SimpleNamespace(ClientError=S3Error)
    def __init__(self):
        self.objects = {}
        self.writes = []

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise S3Error(404)
        data, metadata = self.objects[Key]
        return {'ContentLength': len(data), 'Metadata': metadata}

    def put_object(self, **kw):
        assert kw['IfNoneMatch'] == '*'
        assert kw['CacheControl'].endswith('immutable')
        if kw['Key'] in self.objects:
            raise S3Error(412)
        self.objects[kw['Key']] = (kw['Body'].read(), kw['Metadata'])
        self.writes.append(kw['Key'])


class IOSReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        cache = self.root / 'cache'
        cache.mkdir()
        files = []
        for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'model.safetensors']:
            data = name.encode()
            (cache / name).write_bytes(data)
            files.append({'name': name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'url': 'https://huggingface.co/fake/model/resolve/' + 'a'*40 + '/' + name})
        source = self.root / 'model.json'
        source.write_bytes(encoded({'id': 'test/model', 'revision': 'a'*40, 'files': files}))
        self.plan = prepare(self.root / 'release', source, cache)
        self.plan_path = self.root / 'release/publication.json'
        self.pin_path = self.root / 'app/release_pin.json'
        self.client = FakeS3()

    def check_public(self, entry):
        data = self.client.objects[entry['key']][0]
        self.assertEqual(hashlib.sha256(data).hexdigest(), entry['sha256'])
        self.assertEqual(len(data), entry['bytes'])

    def test_manifest_last_and_republish_reuses_objects(self):
        publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        self.assertEqual(self.client.writes[-1], self.plan['manifest']['key'])
        self.assertEqual(verify(self.pin_path.parent), self.plan['pin'])
        count = len(self.client.writes)
        publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        self.assertEqual(len(self.client.writes), count)
        release = json.loads((self.pin_path.parent / 'release_manifest.json').read_bytes())
        self.assertTrue({'LICENSE', 'NOTICE.txt'}.issubset(f['name'] for f in release['model']['files']))

    def test_failed_public_read_does_not_publish_manifest_or_replace_pin(self):
        self.pin_path.parent.mkdir()
        self.pin_path.write_text('previous-pin')
        def fail(_):
            raise ValueError('public integrity failure')
        with self.assertRaises(ValueError):
            publish(self.plan_path, self.pin_path, self.client, 'bucket', fail)
        self.assertNotIn(self.plan['manifest']['key'], self.client.objects)
        self.assertEqual(self.pin_path.read_text(), 'previous-pin')

    def test_tampered_staging_fails_before_any_write(self):
        Path(self.plan['objects'][-1]['path']).write_text('corrupt')
        with self.assertRaises(ValueError):
            publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        self.assertEqual(self.client.writes, [])

    def test_existing_wrong_object_is_never_overwritten(self):
        first = self.plan['objects'][0]
        self.client.objects[first['key']] = (b'wrong', {'sha256': 'wrong'})
        with self.assertRaises(ValueError):
            publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        self.assertEqual(self.client.writes, [])

    def test_catalog_change_reuses_model_identity_and_objects(self):
        release = json.loads(Path(self.plan['manifest']['path']).read_bytes())
        # Model identity is based on upstream revision plus file bytes, independently of the catalog.
        identity = {'id': release['model']['id'], 'revision': release['model']['revision'],
                    'files': [{k: f[k] for k in ('name', 'sha256', 'bytes')} for f in release['model']['files']]}
        self.assertEqual(release['model']['digest'], hashlib.sha256(encoded(identity)).hexdigest())
        self.assertNotIn('images', release)

    def test_build_gate_rejects_mismatched_bundled_pair(self):
        publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        (self.pin_path.parent / 'release_manifest.json').write_text('{}')
        with self.assertRaises(ValueError):
            verify(self.pin_path.parent)

    def test_external_key_cannot_escape_ios_namespace(self):
        plan = self.plan
        plan['objects'][0]['key'] = 'releases/existing-art/card.png'
        self.plan_path.write_bytes(encoded(plan))
        with self.assertRaises(ValueError):
            publish(self.plan_path, self.pin_path, self.client, 'bucket', self.check_public)
        self.assertEqual(self.client.writes, [])


class ContentReleaseTests(unittest.TestCase):
    def test_v2_contract_does_not_change_bootstrap(self):
        from ios_release import validate_manifest
        source = ROOT / 'ios/WorkoutBuddy/Resources'
        release = json.loads((source / 'release_manifest.json').read_text())
        release['schemaVersion'] = 2
        file = ROOT / 'ios/WorkoutCore/Sources/WorkoutCore/Resources/MotionsPack.bin'
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        origin = 'https://workoutbuddy-images.willemsavenue.com'
        entry = dict(name=file.name, sha256=sha, bytes=file.stat().st_size,
                     url=f'{origin}/ios/artifacts/{sha}/{file.name}')
        release['motions'] = [entry]
        def pin_for(data):
            digest = hashlib.sha256(data).hexdigest()
            return dict(schemaVersion=2, bytes=len(data), sha256=digest,
                        url=f'{origin}/ios/releases/{digest}/manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            data = encoded(release)
            folder = Path(tmp)
            (folder / 'release_manifest.json').write_bytes(data)
            (folder / 'release_pin.json').write_bytes(encoded(pin_for(data)))
            self.assertEqual(verify(folder), pin_for(data))
        for invalid in ([], [entry, entry], [dict(entry, name='../MotionsPack.bin')],
                        [dict(entry, url='https://other.example/asset')]):
            data = encoded(dict(release, motions=invalid))
            with self.assertRaises(ValueError):
                validate_manifest(data, pin_for(data))
        self.assertEqual(verify(source)['schemaVersion'], 1)

    def test_compressed_asset_and_bge_manifest_validation(self):
        from ios_release import compress_raw_deflate, validate_manifest
        source = ROOT / 'ios/WorkoutBuddy/Resources'
        release = json.loads((source / 'release_manifest.json').read_text())
        origin = 'https://workoutbuddy-images.willemsavenue.com'
        rules_raw = (ROOT / 'data/ios/generation_rules.json').read_bytes()
        comp_bytes = compress_raw_deflate(rules_raw)
        comp_sha = hashlib.sha256(comp_bytes).hexdigest()
        release['rules']['compressed'] = {
            'encoding': 'zlib',
            'bytes': len(comp_bytes),
            'sha256': comp_sha,
            'url': f'{origin}/ios/artifacts/{comp_sha}/generation_rules.json.zlib',
        }
        def pin_for(data):
            digest = hashlib.sha256(data).hexdigest()
            return dict(schemaVersion=1, bytes=len(data), sha256=digest,
                        url=f'{origin}/ios/releases/{digest}/manifest.json')
        data = encoded(release)
        self.assertIn('compressed', validate_manifest(data, pin_for(data))['rules'])
        # Reject unknown encoding, oversized compressed bytes, and mismatched path
        for bad_comp in (
            dict(release['rules']['compressed'], encoding='gzip'),
            dict(release['rules']['compressed'], bytes=release['rules']['bytes']),
            dict(release['rules']['compressed'], url=f'{origin}/ios/artifacts/{comp_sha}/wrong.zlib'),
        ):
            bad_release = json.loads(json.dumps(release))
            bad_release['rules']['compressed'] = bad_comp
            bad_data = encoded(bad_release)
            with self.assertRaises(ValueError):
                validate_manifest(bad_data, pin_for(bad_data))
