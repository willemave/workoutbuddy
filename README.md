<h1 align="center">WorkoutBuddy</h1>

<p align="center">
  <strong>Fun workouts, made for you every day.</strong>
</p>

WorkoutBuddy is an offline iOS app that plans weekly strength, HIIT, and Zone 2 workouts from your gear, schedule, and plain-language notes. Planning runs locally on Qwen3.5-0.8B alongside 1,274 offline 3D demos, built-in timers, a SQLite journal, and no account.

<p align="center">
  <img alt="WorkoutBuddy welcome screen introducing personalized on-device workouts" src="docs/app-store-screenshots/iphone69-1-welcome.png" width="23%">
  <img alt="WorkoutBuddy Today screen showing a 35-minute kettlebell strength workout with warm-up" src="docs/app-store-screenshots/iphone69-2-today.png" width="23%">
  <img alt="WorkoutBuddy weekly schedule planner set to 180 minutes across strength, HIIT, and Zone 2" src="docs/app-store-screenshots/iphone69-3-week.png" width="23%">
  <img alt="WorkoutBuddy interactive 3D athlete demo for Kettlebell Swing with form cue and scrubber" src="docs/app-store-screenshots/iphone69-4-demo.png" width="23%">
</p>

<p align="center">
  <sub>Welcome · Today · Weekly schedule · 3D demo</sub>
</p>

## Capabilities

- **Plain-language planning.** Rebuild any week from your kit, schedule, and a note like "quiet HIIT," "easy on knees," or "only dumbbells."
- **1,274 offline 3D demos.** Scrubbable athlete animations and 9 warm-up variants in a 31 MB pack (`MotionsPack.bin`).
- **Timers, logging, and swaps.** Strength set logging, HIIT intervals, Zone 2 sessions, and single-move or day swaps that preserve active constraints.
- **Hard guardrails.** Exclude jumping, floor work, overhead pressing, lunges, wrists, knees, lower-back loading, and unowned or banned gear across main sets and warm-ups.

## How it works

The neural model reads the note into typed controls while Swift (`WorkoutCore`) owns eligibility, volume, equipment rules, and history.

```text
Note + gear + schedule + SQLite log
  -> Qwen3.5-0.8B-4bit + bundled LoRA (MLX-Swift, 1 pass)
  -> 96 logits -> typed CoachDecision (fail-closed in Swift)
  -> deterministic planner (1,004 rules) -> saved week + 3D demos
```

`LocalModel` checks SHA-256 digests and swaps adapters in memory without mutating the downloaded base weights. On `main` (Build 20), it runs the generative intent adapter. Head 1 lives on `daneel/head1-app` behind `WORKOUT_HEAD1` and reuses the same base download.

## Model architecture

Instead of decoding workout JSON token by token on a 0.8B model, Head 1 runs a single-pass multi-head classifier directly into Swift types.

- **Frozen 4-bit base.** First launch downloads `mlx-community/Qwen3.5-0.8B-4bit` once (652 MB, 10 SHA-256-verified files) and keeps it untouched on disk.
- **Bundled 5.46 MB Head 1.** Ships in the app with a 16-layer rank-8 LoRA (scale 16, layers 8–23 across `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,out_proj}`, and `mlp.{up,down}_proj`, 144 tensors, 5.06 MB) and an FP32 linear `DecisionProjection` (`[96, 1024]`, 0.39 MB).
- **Single-pass readout.** With thinking off and `cache: nil`, one forward pass runs over the formatted note, mean-pools the last 9 post-note chat-template hidden states in FP32, and projects straight to 96 logits.
- **Pure `bfloat16` LoRA.** Every adapter tensor is stored and verified in `bfloat16`. `mlx-swift-lm`'s `QLoRALinear` omits input-dtype casting, so `float32` LoRA weights promote `linear_attn.in_proj_qkv` against `bfloat16` GatedDeltaNet state and cause live GPU non-determinism.

| Group | Outputs | Decoding in `CoachDecision` |
| --- | --- | --- |
| Categorical axes (9 groups) | 41 | Argmax over effort, day scope, strength and HIIT formats, styles, variety, complexity, and flow |
| Equipment channels (15 tools) | 30 | 3-way competition (`prefer`, `exclude`, implicit-zero neutral) so one tool cannot trigger both |
| Binary flags | 25 | 13 muscles, 3 soreness regions, `exclusive_only`, `bodyweight_only` at `p > 0.50`; 7 movement-avoidance filters at `p > 0.45` |

Conflicting states such as `bodyweight_only` alongside preferred or exclusive gear throw `invalidProposal` and fail closed.

## Training mix and evaluation

- **Contrastive mix.** `jointmix16-2` trained on 115,056 distinct notes (3.87M tokens) built largely as minimal pairs where small wording flips change specific labels while holding the rest fixed. The mix covers all 96 labels, multi-constraint prompts, local soreness versus injury, soft preference versus exclusivity, multi-sentence equipment revisions and standing bans, scoped effort, and typos, with zero exact or 0.45+ word-trigram overlap against the sealed blind holdout.
- **Factorized loss and schedule.** The MLX objective sums softmax cross-entropy across the 9 categorical groups, 3-way softmax with an implicit zero neutral logit per tool, and binary cross-entropy over the 25 flags, normalized over 49 decision channels (`0.05` label smoothing, `0.5` class balance). Prefix layers stay cached while layers 8–23 and the head train for 2 epochs at batch 32 (7,192 updates) with an FP32 master optimizer, gradient clipping, and cosine LRs (`8e-5` LoRA, `2e-3` head).
- **Parity and blind grade.** Native Swift (`LocalModel` / `DecisionProbe`) reproduced all 187,872 logits across 1,957 dev notes. On 100 dev pairs (3 seeds, 4 weeks), the integrated Head 1 app passed both sides in 1,012 of 1,200 paired weeks versus 459 on Build 20. On the sealed 100-pair blind guardrail suite (2,400 week-attempts per arm, grading gear bans, tagged movement filters, and infeasible refusals rather than preference uptake or 3D joint angles), Head 1 reached 2,376 compliant weeks with zero banned-gear or tagged-safety leaks versus 1,801 on Build 20.

## Build and test

Requires Xcode with iOS 26 SDK, Swift 6.0, and Python 3.

```bash
cd ios/WorkoutCore && swift test
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme WorkoutBuddy \
  -destination 'generic/platform=iOS Simulator' build CODE_SIGNING_ALLOWED=NO
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme ModelSmoke \
  -destination 'platform=macOS' build CODE_SIGNING_ALLOWED=NO
python3 -m unittest discover -s tests
```

The standalone SQLite catalog CLI (`./workoutbuddy.py`) and build scripts remain in the repo root and `scripts/`.
