# Exercise-first catalog design

Date: 2026-08-08
Status: approved and implemented

## Goal

Make WorkoutBuddy an exercise catalog rather than a workout/routine catalog.
An agent should be able to find or sample a unique exercise, understand why it
matches, show its illustration, and link to useful source material without
navigating workout occurrences.

## Decisions

- The shipped SQLite database contains exercises, normalized facets, aliases,
  source records, exercise-to-source links, and an exercise FTS index.
- Workout, workout-occurrence, workout FTS, and move-link objects are not part
  of the runtime schema.
- There is no compatibility layer and no `show` command.
- The CLI has two commands: `search` and `random`.
- Full-text search and normalized metadata serve different purposes and are
  both retained:
  - FTS handles names, aliases, descriptions, categories, equipment, focus,
    and source titles for fluid discovery.
  - facet tables provide exact category, equipment, and focus filters and make
    those values safe to combine programmatically.
- Every exercise has one deterministic primary source and may retain alternate
  sources. Search responses return the primary source plus a bounded `sources`
  array so no second lookup is required.
- Existing illustrations stay attached to their exercise IDs. User-facing alt
  text describes the exercise itself and does not describe the image layout.
- Legacy workout JSON is retained only as recoverable curation provenance and
  migration input. It is not checksummed into schema v2 and is not read by the
  shipped database or CLI.

## Runtime schema

| Object | Purpose |
| --- | --- |
| `catalog_metadata` | Schema version, data version, and canonical checksums |
| `exercises` | One row per canonical exercise, including description and image metadata |
| `facet_values` | Normalized category, equipment, and focus vocabulary |
| `exercise_facets` | Many-to-many exact metadata assignments |
| `exercise_aliases` | Alternate names included in search |
| `sources` | Deduplicated source URLs and titles |
| `exercise_sources` | Ranked primary and alternate sources per exercise |
| `exercise_fts` | Denormalized FTS5 search document per exercise |
| `exercise_catalog` | Read-friendly one-row-per-exercise view with JSON arrays |

## CLI contract

`search [query]` accepts optional `--category`, `--equipment`, `--focus`, and
`--difficulty` filters. `random [query]` uses the same filters, plus `--count`
and an optional deterministic `--seed`.

Both commands return complete exercise objects: IDs and names, description,
difficulty and confidence, native category/equipment/focus/alias arrays, image
URL and alt text, primary source, source count, alternate sources, and search
score. Human-readable output is available, but agent prompt guidance uses JSON.

## Release flow

1. Curate or migrate source records into the schema-v2 canonical JSON files.
2. Review identity, facets, descriptions, source ranking, and image links.
3. Version the canonical catalog and record exact checksums.
4. Build `skills/workoutbuddy/data/exercise_catalog.sqlite` directly from the
   canonical sources.
5. Validate schema, counts, foreign keys, FTS coverage, source invariants,
   metadata coverage, and CLI behavior.

## Acceptance criteria

- A free-text query such as `physical therapy` finds relevant exercises without
  first choosing a category.
- Exact filters can be combined with free text and always return matching facet
  values.
- `random` samples only from the filtered pool and is reproducible with a seed.
- Search results contain all useful metadata, illustration fields, and links in
  one response.
- The runtime database contains no legacy workout objects.
- The packaged CLI exposes only `search` and `random`.
- Canonical inputs reproduce the shipped database deterministically.
