# LLM exercise deduplication policy

This policy defines the semantic target for the Luna/DeepSeek exercise cleanup.
It is intentionally stricter than broad semantic similarity.

## Record kinds

- `atomic_exercise`: one prescribed movement.
- `compound_exercise`: two or more prescribed movements intentionally combined.
- `transition_or_instruction`: a cue such as “switch sides”, “repeat circuit”, or “rest”.
- `non_exercise_noise`: promotional, navigation, social, disclaimer, or unrelated text.

## Pair relationships

- `exact_alias`: the two names can share one public exercise identity without losing any prescribed movement, equipment, stance, direction, laterality, load-position, tempo, or impact distinction. Spelling, punctuation, abbreviation, and singular/plural differences are allowed.
- `same_family_variant`: the same base movement family with a meaningful prescription difference.
- `anchor_contains_candidate`: the anchor is a compound exercise containing the candidate movement.
- `candidate_contains_anchor`: the candidate is a compound exercise containing the anchor movement.
- `unrelated`: neither an alias, family variant, nor component relationship.
- `unsure`: the supplied text is insufficient or genuinely ambiguous.

Only `exact_alias` is eligible to create an identity edge. Family and compound
relationships remain typed graph edges and must never be unioned into identity
clusters. Both records must be `atomic_exercise` or `compound_exercise` before
an exact-alias edge is legal. Equivalent instructions, promotions, metadata,
or other noise remain `unrelated` for exercise identity.

## Merge-safety examples

- `Glute Bridge` / `Glute Bridges`: `exact_alias`.
- `DB RDL` / `Dumbbell Romanian Deadlift`: `exact_alias`.
- `TRX Inverted Row` / `TRX Row`: `same_family_variant`; the explicit modifier is preserved.
- `Glute Bridge` / `B-Stance Glute Bridge`: `same_family_variant`.
- `Push Press` / `Chest Press`: `unrelated`.
- `Glute Bridge + Chest Press` / `Glute Bridge`: `anchor_contains_candidate`.
- `Switch Sides` / `Alternating Side Lunge`: `unrelated`; the first record is an instruction.

## Acceptance rule

The pipeline is report-only. A proposed exact alias is silver only when the two
role-reversed Luna judgments agree at high confidence and deterministic
structure checks find no conflict. The conservative path also requires an
independent DeepSeek audit to return high-confidence `exact_alias`. An
explicitly selected active-learning path may instead approve high-confidence,
role-reversed Luna agreement after the same record-kind, explicit-modifier,
compound-structure, and cluster-bridge guards.
Disagreements, low-confidence decisions, missing record labels, noise removals,
and dangerous cluster bridges require review.

Approved edges are assembled with constrained unioning. A union is rejected if
it would exceed 12 members or if any observed cross-component pair is not an
approved exact alias. This prevents transitive alias chains from swallowing a
known variant, component, unrelated, or unresolved relationship.

## Luna-distilled active learning

Broader deduplication rounds use Luna as the teacher and a cheap local model as
the candidate ranker. The local model learns separate probabilities for exact
identity and same-family membership from prior structured Luna judgments. Its
validation split is candidate-disjoint: an exercise occurrence held out for
validation does not appear in training pairs.

The ranker searches between current identity groups, not raw occurrences, and
selects likely exact aliases, uncertain exact boundaries, and high-probability
family neighbors. Luna then grades each selected neighborhood in both anchor
directions. Student scores are never merge authority; only accepted exact-alias
grades can add identity edges, and the existing explicit-modifier and compound
guards still apply. Same-family grades populate taxonomy without flattening
prescription-bearing variants.

## Movement-family catalog mode

When the product target is the smallest useful exercise catalog rather than a
prescription-level identity catalog, Luna's `canonical_base` becomes the public
canonical key. Equipment, side, stance, load, tempo, and impact distinctions
remain preserved in each workout occurrence's `raw_name`; they no longer create
separate catalog rows. Workouts, move order, timestamps, and raw occurrence
names must remain unchanged.

Family mode groups equal normalized `canonical_base` values only. It does not
transitively union `same_family_variant` edges, because noisy family bridges can
otherwise create implausibly large connected components. Non-exercise noise and
instructions each use one typed placeholder identity so their raw occurrences
remain addressable without polluting the exercise catalog with hundreds of
pseudo-exercises. Unlabeled rows remain separate fallbacks.
