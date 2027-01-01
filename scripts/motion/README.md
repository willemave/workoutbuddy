# Offline 3D demos

Run from the repository root on an Apple Silicon Mac with Xcode. App builds use the checked-in mesh and motion pack. When changing the sculpt, regenerate and verify the mesh before compiling the motions. The camera fit depends on the skinned surface.

```sh
uv venv --python 3.13 .cache/motion
source .cache/motion/bin/activate
uv pip install numpy==2.5.5 scipy==1.18.1 pillow==13.0.0 scikit-image==0.26.0 fast-simplification==0.2.0
python scripts/motion/generate_athlete_mesh.py
python scripts/motion/generate_athlete_mesh.py --female
python scripts/motion/verify_athlete_mesh.py --mesh ios/WorkoutBuddy/Resources/AthleteFemale.bin
python scripts/motion/verify_athlete_mesh.py --render-dir /tmp/athlete-review
python scripts/motion/compile_motions.py --sheet /tmp/poses.png --ids glute-bridge plank burpee
python -m unittest discover -s scripts/motion -p 'test*.py'
(cd ios/WorkoutCore && swift test --filter MotionTests)
python scripts/pipeline/ingest_content.py scripts/pipeline/examples.json --dry-run
```

The [compiler](compile_motions.py) first round-trips the 64 frozen [Build 8 definitions](reference/) through the Swift reader at their original 121 samples on each side. It builds the new tracks separately. Before replacing the pack, the [checker](check/main.swift) samples each track at least 241 times and at least 60 times per second. It checks limb lengths, joint rotations, skin stretch, elbow and knee folds, floor clearance and loop closure. Alternating clips must meet the opposite side at every landmark. The camera fit includes the skinned body, weights and supports at 11 orbit angles.

The checker measures both athletes and uses the larger horizontal and vertical bounds at each camera angle. Add `--female` to render the second athlete on a review sheet.

The [motion tests](test_flight.py) use the **bundled** pack. They check flight, pressure under the supports and exercise-specific actions. Run them after compiling. Check the normal app views too. A plausible trajectory can still teach the wrong variant.

## Movement references

- For [jumps](dynamics.py) and [bounds](locomotion.py), the mass centre follows gravity at 9.80665 m/s² during free flight. The 0.28 s Jump Squat flight and the timing of the push and landing come from [Lee & Lee’s force-plate trials](https://doi.org/10.5281/zenodo.19632046) (CC BY 4.0). [Optical markers](https://doi.org/10.5281/zenodo.18399031) inform squat depth, jack timing and high knees.
- The [full burpee](https://www.nasm.org/resource-center/exercise-library/squat-thrust-burpees) has two hops with pressure under the palms, a push-up and one free jump. The 0.24 s jump is an animation choice informed by a [single-athlete pilot](https://ojs.uniba.sk/sportveda/article/view/584). For [walkouts](walkouts.py), distinguish Hand Walkout starting in plank from Inchworm Walkout starting upright.
- [Balance](momentum.py) uses a [Dempster/Winter segment model](https://courses.grainger.illinois.edu/me481/sp2021/Anthro-Winter.pdf) with an approximate trunk inertia. [Stationary side lunges](https://doi.org/10.5281/zenodo.23104965) inform the loaded stance. The app adds a step out and back. [Sideways walking](https://doi.org/10.60895/REDATA/BGJLCH) informs the lead and trailing foot timing in Step Touch.
- [ULTRA](https://doi.org/10.6084/m9.figshare.28751156.v1) informed the slow curl timing and shoulder surface travel during raises. Marker excursions are checks on the silhouette. They don't measure internal joint centres or prescribe an individual range.

## Add a move

Run `python scripts/motion/catalog_coverage.py` for exact regular-demo ID matches. The report excludes empty routines. `--queue` prints the gaps with routine labels, equipment and primary sources. Compare the variant in the footage with its cue and intended equipment. A repeated catalog ID can refer to different variants in different routines.

For a pattern already in [variants.json](variants.json), copy a similar row into a separate JSON array. Use the exact catalog ID, its [family](variants.py), that family's movement controls, cycle duration in seconds, camera yaw in degrees and four cues. Optional stops are increasing fractions of one cycle beginning at zero. Preview only the new rows in a scratch directory.

```sh
preview=$(mktemp -d)
python scripts/motion/compile_motions.py --variants "$BATCH" \
  --output "$preview/MotionsPack.bin" --sheet "$preview/poses.png"
```

Set `BATCH` to the array's path. Preview rejects IDs that are already published. After reviewing the movement and adding form checks, append the accepted rows to [variants.json](variants.json) and rerun the full compiler and tests above. To review existing entries, use `--preview --ids air-squat squat-hold` in place of `--variants "$BATCH"`. The [release guide](../../docs/initiatives/2026-11-14-ios-asset-releases.md#optional-3d-library-download) covers the optional R2 download.

Check the app cue, equipment and source sequence before choosing a movement. Review the setup, working position, return and side change. Use the same exercise ID throughout. A different grip, support or range can need a distinct demo. Tracks tagged with `warmupFor` stay out of regular workout coverage. For unilateral warm-ups use `sideSet` of `reps` or `hold`, supply a mirrored track and keep `alternating` false. The timer reserves three seconds at the midpoint for changing sides.

Use [moves.json](moves.json) for a hold or a symmetric sagittal sequence. A hold references a source ID and phase. A sequence has four channels. Each key begins with a sample index at 100 Hz. Pelvis keys give Y, Z and torso tilt from vertical toward +Z. Toes give right toe XYZ. Heel gives foot roll. Wrists give right wrist XYZ and palm angle above horizontal. Use metres and degrees. Each group is a clamped cubic spline that starts and finishes at rest. Between groups the previous endpoint stays fixed. Match the next start exactly so planted contacts cannot slide. The burpee’s control points are fitted to the segment model. Recheck pressure, acceleration and toe roll after changing any keys or their precision.

For a new movement pattern, use the [joint and grip solvers](kinematics.py) to bake tracks in metres. Supply camera target XYZ and distance, four increasing stops starting at zero and four cues. Leave 0.8 s per cue, including the return, or the player will hold the key cue while moving. Scrubbing always exposes all four.

Review a complete loop and both sides from multiple angles in SceneKit. The review sheet uses the app's [scene](../../ios/WorkoutBuddy/Views/AthleteScene.swift), including equipment and the floor. It shows the four cue positions on the starting side. A still cannot check timing or the switch.

## Draft from a video

Choose a short, single-person, full-body clip you can use. Start and end in the same stance. Use a stable camera, with one foot planted. The initial solver targets standing moves and backward steps. It cannot recover airborne root travel, bench support or prone contacts from a single view.

The extractor requests 30 frames per second and counts each decoded timestamp once. It requires both endpoints, 13 finite landmarks per detection, at least 12 usable observations per second on average, 80% coverage of decoded frames, and gaps of at most 0.20 seconds. It interpolates by source time before smoothing. The fitter rejects stationary clips and apparent sideways steps. These are draft quality checks. Compare with a second angle or a measured movement reference before approving a clip, especially for squat depth and foot placement.

```sh
swift scripts/motion/extract_video_motion.swift rep.mov --start 0 --end 2.8 --id draft-lunge --output /tmp/draft.json
python scripts/motion/compile_motions.py --clip /tmp/draft.json --output /tmp/MotionsPack.bin --sheet /tmp/review.png --ids draft-lunge
```

Optional flags include --mirror, --surface floor|mat|bench and --prop none|pair|shared|hanging|bell|rack|chopTrace. These are author annotations. Vision supplies hip-relative joints, with inferred depth. The fitter interpolates short detection gaps, estimates the support foot, pins its ankle, solves fixed-length limbs and infers the head, toes and hands. It closes the loop and checks the Swift rig. Check the ankle choice, hand placement, equipment and pose against the source. Replace generic cues and stops before moving a reviewed JSON into the clips directory. A draft never changes bundled assets.

## Binary contracts

- Athlete.bin and AthleteFemale.bin use WBAT, little-endian UInt32 schema 2, vertex count and index count. Contiguous arrays store Float32 positions, normals and linear RGB (12-byte rows), Float32 weights, UInt16 bone indices and UInt16 triangle indices. The [generator](generate_athlete_mesh.py) converts sRGB once. [Mesh storage](mesh_binary.py) and [AthleteRig](../../ios/WorkoutCore/Sources/WorkoutCore/AthleteRig.swift) share 69 bind positions in metres, Y up and Z forward. The reader accepts old schema 1 meshes using the first 23 bones. Ship the new reader before distributing schema 2 meshes or tracks that require the new rig.
- MotionsPack.bin starts with WBMP, little-endian UInt32 version and padded JSON byte count, a four-byte-aligned index and one record per entry. The final 32 bytes are SHA-256 of all preceding bytes. Integrity checking alone cannot authenticate a download.

Each sample has 76 Float32 values. They represent pelvis, chest, head, two sets of hip/knee/ankle/toe/shoulder/elbow/wrist/fingers/shoe axis/grip axis, weight, camera target and distance. Zero vectors denote absent optional axes and weight.

[WBMP 2](motion_pack.py) stores a UInt32 byte length and one zlib stream per exercise. The samples are lossless. Take the difference between consecutive UInt32 bit patterns modulo 2³² with zero as the initial value. Group by byte plane from low to high, then channel, then time. An entry with `hasMirror` exchanges sides and reflects X on the landmarks before interpolation, reverses each shoe axis and preserves the camera. The compiler verifies that this recovers the entire supplied second track. The [reader](../../ios/WorkoutCore/Sources/WorkoutCore/MotionSamples.swift) validates each stream at load and keeps up to four expanded tracks during playback. The limits are 64 MiB on disk, 512 MiB of cumulative first-side samples and 3,601 frames per entry. WBMP 1 still reads plain little-endian Float32 samples followed by any explicit second track.

For `battleRopes` and `invertedRopes`, the weight vector is a fixed post and the grip axis points to the thumb. The [rope model](../../ios/WorkoutCore/Sources/WorkoutCore/BattleRopes.swift) samples the earlier hand positions to show an outgoing wave. It uses the [reported rope dimensions](https://pmc.ncbi.nlm.nih.gov/articles/PMC5601236/) and an [assumed 40 N transverse coefficient](https://doi.org/10.5281/zenodo.25134425). It models the first five metres with a ground constraint. Reflections from the post and the forces a particular user produces are outside this approximation. The camera frames the hands and first metre so the athlete remains legible.

On the [15° board](slant_board.py), use `feetUpBoard` to secure both shoes under the roller, or `headUpBoard` to grip the ends of the same bar for leg raises. The compiler checks the bar, roller, support post and contact at the back or hips. The board angle, grip diameter and height come from [the bench model](../../ios/WorkoutCore/Sources/WorkoutCore/MotionEquipment.swift).

Place the [loop](../../ios/WorkoutCore/Sources/WorkoutCore/LegBand.swift) above the knees (`thighBand`), below the knees (`calfBand`) or above the shoes (`ankleBand`). Each position uses different WBAT 2 leg contours. The thigh wrap has the proportions of a [short exercise loop](https://artzt.eu/en/products/artztvitality-rubber-band). The compiler checks the wrap and both spans against the posed legs and the floor. The solver treats band tension as internal to the legs. It cannot infer an athlete’s chosen resistance.

For [handled tubes](resistance_tubes.py), anchor both ends under the lead shoe (`splitTube`) or stand on the tube with both feet (`resistanceTube`). Keep the anchoring shoes planted throughout. The compiler checks each handle, its straps, the connector and the line to the tread against the moving body. The balance solver treats the pull between a foot and a hand as internal. The visible length alone cannot establish resistance or the tube’s rated stretch.

For suspension exercises, the weight vector fixes the overhead mount. Choose `straps` when holding the rubber grips. Use `palmStraps` for [open-handed Pilates](strap_pilates.py), where the palms press down into the fabric with fingers extended. The compiler checks palm support and grip clearance as the hands turn.

Choose `heelStraps` for [face-up curls](heel_curls.py) and `toeStraps` for [face-down planks](suspended_planks.py). Use `rearCradle` for [single-foot lunges](suspended_lunges.py) with one loop over the first shoe and the other foot planted. The [grip](../../ios/WorkoutCore/Sources/WorkoutCore/MotionEquipment.swift) crosses the tread. The loop supports the heel or the laces as the shoe turns. The compiler checks both contacts, constant strap length and the direction of pull. Check the movement from the side and along the legs, including the far foot during a single-leg curl.

For `barbell`, set the weight vector to the shaft midpoint and each grip axis toward the thumb. The [bar](../../ios/WorkoutCore/Sources/WorkoutCore/MotionEquipment.swift) uses the [IWF men’s dimensions](https://iwf.sport/wp-content/uploads/downloads/2015/11/IWF-Guidelines_Sport-Equipment-Licensing.pdf) and [450 × 35 mm plates](https://eleiko.com/en/equipment/plates/weightlifting/3085231-10-eleiko-iwf-weightlifting-competition-plate-10-kg). The compiler checks both hands against the 28 mm shaft between the collars, and checks the sleeves and plates for floor clearance. The illustrated plates do not set a training load.

Bundle new formats and prop names with their reader. Send WBMP 2 and WBAT 2 to a download channel only when every client on that channel can read both. Keep older channels on their compatible formats.

Keep every entry’s `rigVersion` equal to the mesh schema. An absent version means WBAT 1. The [installer](../../ios/WorkoutCore/Sources/WorkoutCore/ContentAssets.swift) rejects mixed generations. Bundled WBAT 2 demos take precedence over same-ID WBAT 1 downloads so corrected movements and equipment survive an upgrade. A legacy download can still add a catalog exercise if it includes its original mesh. Without that mesh every legacy ID needs a bundled replacement.

Video QA reports the RMS difference in relative ankle displacement between the scaled, smoothed observations and the fitted track, in metres. Slip and loop errors measure the constraints imposed by the solver. They cannot establish pose accuracy. Forward and backward steps are ambiguous from hip-relative motion, so use backward steps only. The tool rejects large differential foot lifts, but cannot reliably detect a jump with both feet together or a second person outside Vision’s chosen subject.
