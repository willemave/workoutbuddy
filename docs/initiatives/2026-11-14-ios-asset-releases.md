# Immutable iOS asset releases

Each app build bundles `release_pin.json` and the exact small `release_manifest.json`
whose SHA-256 appears in that pin. The manifest ties together Qwen3.5 0.8B 4-bit,
the SQLite catalog, and generation rules. Release builds exclude the development
SQLite/model-manifest fixtures and fail if no valid release pin is present.

## R2 layout

```
ios/artifacts/<file-sha256>/<original-filename>
ios/releases/<manifest-sha256>/manifest.json
releases/<independent-image-version>/cards/<exercise>.png
```

The first two namespaces are new. Existing illustration keys are untouched.
Catalog rows reference exact image URLs, so the catalog pins the image versions it
uses; a model change does not regenerate images. To adopt a new image revision,
update canonical image URLs and publish a new catalog release. Retain old R2
objects while any supported app build or historical workout may reference them.
The v1 bootstrap has no mutable pointer. The optional v2 channel below updates only companion files.

Identical files reuse the same R2 key across app builds. The model-set digest
includes its upstream identity/revision and sorted filenames/checksums/sizes, not
the catalog or host URL. Catalog-only releases therefore reuse the installed model.
SQLite/rules are checked as one release before either is opened for the app.

## Publication and build

1. Export/validate canonical SQLite and reviewed generation rules.
2. Obtain model files from the full pinned upstream revision, reusing verified local
   files where available. Include the Apache license and provenance notice.
3. Stage the immutable objects and release manifest locally.
4. Run Python and Swift tests, then run the exact device installer against the
   staged model/catalog/rules using a file-backed transport. This gate validates
   the actual new release, independently of the Debug fixtures.
5. Upload missing objects with conditional create (`If-None-Match: *`). Existing
   mismatching objects fail publication rather than being overwritten.
6. Read every object through its public HTTPS URL and verify size and SHA-256.
7. Publish and publicly verify the root manifest **last**.
8. Write the app's bundled manifest and pin, regenerate Xcode, then build Release.

The bundled pair may briefly mismatch if publication is interrupted between local
renames; the build gate detects that mismatch and fails. Rerunning publication
recovers. Network publication never runs implicitly when opening/building Xcode.
R2 credentials remain in the build environment/AWS credential provider chain.

Cloudflare documents a [5 GiB single-PUT limit](https://developers.cloudflare.com/r2/platform/limits/)
and [atomic conditional writes](https://developers.cloudflare.com/r2/api/s3/conditional-operations/).
The current 625 MB weight file fits one conditional PUT. The public custom domain
must serve byte ranges; a representative existing image returned HTTP 206 with
an exact 32-byte range during validation. New model objects still require their
own live verification after upload.

## Device installation

First launch checks its exact bundled pin. Missing assets produce a setup screen
with download size and a cellular switch (off by default). After the person starts
the download, SQLite, rules and the model are fetched from R2. This is around
660 MB for the initial release, including an 8 MB catalog. The app presents the
large download before starting it, consistent with Apple's additional-resource
[App Review guidance](https://developer.apple.com/app-store/review/guidelines/#minimum-functionality).

The installer stores assets under Application Support, excluded from backup.
Files are downloaded into `.partial` files in 8 MiB HTTP Range chunks, with each
completed chunk flushed to disk. Pausing, backgrounding, or terminating the app
leaves those checkpoints for the next resume. Downloads run in the foreground;
this implementation does not promise continued transfer while suspended.

Files must match their complete SHA-256/size before moving into their final paths.
SQLite `quick_check`, supported schema, catalog version/count, FTS access, and rule
references must pass before the installation receipt is written. On later launches the installer checks the pinned manifest, receipt, model marker,
and each file’s size, inode and modification date. A legacy receipt or mismatch
runs full verification again. Verified assets work offline.
The installer keeps the current release/model set, pruning older SHA
folders only after a successful activation. Old remote R2 releases remain available
for builds pinned to them; installed old model copies are not useful to a newer app. Free storage is checked conservatively.

History is a separate writable database and is opened before any asset download.
Failed downloads expose retry and journal export, never a history-reset suggestion.
Saved sessions contain exercise snapshots plus the asset release SHA, so a later
catalog cannot rewrite an older workout. No remote release updates personal history.

## Tests and remaining operational setup

Python tests cover manifest-last ordering, public-read failures preserving the old
pin, corrupted staged objects, immutable-key conflicts and repeat publication.
Swift tests cover chunk resume, corruption, invalid ranges, compatibility failure
preserving the prior receipt/history, offline startup and model reuse across
catalog releases. Existing simulator session/log/timer tests remain Debug-only
fixtures and do not claim proof of live R2 downloading.

The initial release was published on November 15, 2026 to the existing
`workoutbuddy-images` bucket. Its SHA is
`3e3bcba199feca33ebc8dace242b73a5b338c3f0079e715cb3e1b33216178bae`.
All 14 assets (660,450,797 bytes) passed anonymous public size/SHA checks; large
files also passed byte-range checks before the manifest and app pin were written.
The exact release contains Qwen3.5 0.8B 4-bit, the 3,279-exercise SQLite catalog,
generation rules, and model license/notice. Image objects were unchanged.

The original August image uploader used a one-day token, now expired. The
replacement approved for this publication is also scoped to object read/write
in this bucket and expires November 16, 2026. Future uploads require valid build
credentials; public app downloads need no credentials and remain available after
the upload token expires. Secrets are never bundled in the app or committed.

Runtime verification on November 15 used the Release simulator build, without
Debug fixture flags. On first launch the app fetched the complete 660.5 MB set
from R2, verified it, wrote the expected installation receipt, and left no partial
files. A cold relaunch reused those installed files and opened equipment setup
on the iPhone 17 Pro simulator. MLX inference requires a physical iPhone; this
check establishes real asset delivery and startup, not iPhone model performance.

The expiring upload profile is `workoutbuddy-r2`, stored in
`~/.config/workoutbuddy/r2-upload.credentials` with mode 0600. Set
`AWS_SHARED_CREDENTIALS_FILE` to that path and `AWS_PROFILE=workoutbuddy-r2`
for another upload before expiration.

## Signed workout content (v2)

Build 8 and all v1 pins continue to use the immutable bootstrap. A new app can opt into a separate channel by setting the Xcode build setting `WORKOUT_CONTENT_PUBLIC_KEY` to the Base64 encoding of the raw 32-byte Ed25519 public key. Without it, the app uses the bundle and makes no channel requests. Keep the signing key on an offline signing host. No production key is supplied here.

Prepare a complete snapshot. Choose groups explicitly. Omitted groups revert to bundled versions, including Score. A changed Search head needs a matching weekly catalog manifest. The encoder and Qwen base stay fixed. Use the published v1 plan and its exact staged objects because the current database exporter may produce different rules.

```sh
python3 scripts/ios_release.py --output "$STAGE" --model-cache "$MODEL" \
  --base-plan "$V1_PLAN" --group weeklyCatalog --group searchAdapter --group scoreAdapter --group motions
swift run --package-path ios/WorkoutCore AssetReleaseCheck "$STAGE/publication.json" "$VALIDATION_DIR"
uv run --with cryptography scripts/test_workout_channel.py
```

Use an isolated validation directory. Review the manifest, asset checksums, motion sheets and evaluation scorecard before signing. On the offline host with Python cryptography installed, run `python3 scripts/workout_channel.py publication.json --sequence N` with a raw 32-byte Ed25519 seed supplied over standard input by the offline signer. The plan must reference the reviewed manifest on that host. Transfer only the signed stdout envelope back. Never store a seed in the repo, build settings, CI or the plan.

The existing publisher accepts `--signed-pointer FILE --public-key BASE64` with the v2 plan. Without the envelope it publishes immutable objects only. It never rewrites v1 pins for v2. It verifies the public objects before conditionally writing `ios/channels/v2/latest.json`. Bypass CDN caching on that path. The sequence increases for every change, including rollback to an earlier reviewed digest. Repeating the identical envelope is safe. A stale host can delay new updates. Devices reject older sequences after accepting a newer one.

Settings checks on demand. Content can reuse matching bundled and installed files. A single atomic signed receipt activates a snapshot after validation. Invalid local content falls back to the bundle. Existing drafts retain their exercises. Feedback sharing is separate and manual. Only swaps recorded after this upgrade can supply a replacement. An excluded exercise with no replacement provides no training label.

### Optional 3D library download

The default `WORKOUT_DOWNLOAD_MOTIONS=NO` bundles the full reviewed pack. To deliver it from R2, keep the existing v1 pin and use a motion-only snapshot. Run the [motion checks](../../scripts/motion/README.md) and stage the exact app assets in a fresh directory.

```sh
python3 scripts/ios_release.py --output "$STAGE" --model-cache "$MODEL" \
  --base-plan "$V1_PLAN" --group motions
swift run --package-path ios/WorkoutCore AssetReleaseCheck "$STAGE/publication.json" "$VALIDATION_DIR"
```

Use the signing and publication steps above with that plan. Confirm the public pointer verifies against the build's key, that the base matches the bundled manifest and that byte ranges work on the public pack URL. Publish WBMP 2 only to compatible readers. Older readers can keep using their bundled files. The bootstrap script `ios/scripts/release.sh` publishes a base release, so skip it for content updates.

Set `WORKOUT_DOWNLOAD_MOTIONS=YES` and `WORKOUT_CONTENT_PUBLIC_KEY` together on the app target or the `xcodebuild` command line. The [build step](../../scripts/motion/bundle_motions.py) keeps the athlete, planner, day edits, pinned fallbacks and all warm-up variants in the app. The package and publication source retain every demo.

After setup, a fresh install with no active receipt checks the channel once. It can accept just the Motions group automatically. Settings handles further updates and snapshots that also change the planner. The app reuses a matching local athlete. It can resume completed 8 MiB ranges of the same signed pack on the next launch or in Settings. A failed check leaves offline demos usable. Verify first launch, an interrupted transfer, offline reopen and Settings on the release candidate.
