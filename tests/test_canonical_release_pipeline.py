from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_skill_database import build_database  # noqa: E402
from canonical_catalog import DEFAULT_CATALOG, load_catalog  # noqa: E402
from validate_production_database import validate  # noqa: E402


SHIPPED_DB = ROOT / "skills" / "workoutbuddy" / "data" / "exercise_catalog.sqlite"


class CanonicalReleasePipelineTests(unittest.TestCase):
    def test_canonical_catalog_is_internally_consistent(self) -> None:
        if not DEFAULT_CATALOG.exists():
            self.skipTest("Local canonical catalog source files are gitignored and not present")
        catalog, data = load_catalog(DEFAULT_CATALOG)
        self.assertEqual(catalog["schema_version"], 2)
        self.assertEqual(catalog["counts"]["exercises"], 3279)
        self.assertNotIn("non-exercise-noise", {row["id"] for row in data["exercises"]})
        self.assertTrue(all(row["description"] for row in data["exercises"]))
        self.assertTrue(all(row["image_url"].startswith("https://") for row in data["exercises"]))
        self.assertTrue(all("four-panel" not in row["image_alt"].lower() for row in data["exercises"]))

    def test_release_database_and_cli_are_exercise_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            if DEFAULT_CATALOG.exists():
                catalog, _ = load_catalog(DEFAULT_CATALOG)
                output = Path(temporary_directory) / "exercise_catalog.sqlite"
                report = build_database(DEFAULT_CATALOG, output)
                self.assertEqual(report["data_version"], catalog["data_version"])
                expected_count = catalog["counts"]["exercises"]
            else:
                output = SHIPPED_DB
                expected_count = 3279
            validation = validate(output)
            self.assertTrue(validation["ok"], validation)
            connection = sqlite3.connect(output)
            try:
                objects = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                    )
                }
                self.assertFalse(
                    {"workouts", "workout_exercises", "workout_fts", "move_links", "sources", "exercise_sources"}
                    & objects
                )
                self.assertTrue(
                    {
                        "exercises",
                        "facet_values",
                        "exercise_facets",
                        "exercise_aliases",
                        "exercise_fts",
                        "exercise_catalog",
                    }
                    <= objects
                )
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM exercises").fetchone()[0],
                    expected_count,
                )
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM exercise_catalog").fetchone()[0],
                    expected_count,
                )
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM exercise_fts").fetchone()[0],
                    expected_count,
                )
            finally:
                connection.close()

            physical_therapy = self.run_cli(output, "search", "physical therapy", "--limit", "5")
            self.assertEqual(len(physical_therapy), 5)
            self.assertTrue(
                all(any("Physical Therapy" in value for value in row["categories"]) for row in physical_therapy)
            )

            kettlebell_core = self.run_cli(output, "search", "kettlebell core", "--limit", "20")
            ids = [row["id"] for row in kettlebell_core]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(isinstance(row["equipment"], list) for row in kettlebell_core))
            self.assertTrue(all(isinstance(row["sources"], list) for row in kettlebell_core))
            self.assertTrue(all(row["image_alt"].startswith("Illustration demonstrating ") for row in kettlebell_core))

            first_random = self.run_cli(
                output,
                "random",
                "--equipment",
                "kettlebell",
                "--focus",
                "core",
                "--difficulty",
                "medium",
                "--count",
                "4",
                "--seed",
                "17",
            )
            second_random = self.run_cli(
                output,
                "random",
                "--equipment",
                "kettlebell",
                "--focus",
                "core",
                "--difficulty",
                "medium",
                "--count",
                "4",
                "--seed",
                "17",
            )
            self.assertEqual(first_random, second_random)
            self.assertTrue(all(row["difficulty"] == "medium" for row in first_random))
            self.assertTrue(all("Kettlebell" in row["equipment"] for row in first_random))
            self.assertTrue(all("Core" in row["focus"] for row in first_random))

            hierarchical_category = self.run_cli(
                output,
                "search",
                "--category",
                "physical therapy",
                "--limit",
                "25",
            )
            self.assertEqual(len(hierarchical_category), 25)
            self.assertTrue(
                all(
                    any(
                        value == "Physical Therapy" or value.startswith("Physical Therapy / ")
                        for value in row["categories"]
                    )
                    for row in hierarchical_category
                )
            )
            self.assertEqual(
                self.run_cli(output, "search", "--equipment", "bar", "--limit", "5"),
                [],
            )

            vocabulary = self.run_cli_object(output, "categories")
            connection = sqlite3.connect(output)
            try:
                expected_vocabulary = {
                    "categories": [
                        row[0]
                        for row in connection.execute(
                            "SELECT path FROM facet_values WHERE facet_type = 'category' ORDER BY path"
                        )
                    ],
                    "equipment": [
                        row[0]
                        for row in connection.execute(
                            "SELECT path FROM facet_values WHERE facet_type = 'equipment' ORDER BY path"
                        )
                    ],
                }
            finally:
                connection.close()
            self.assertEqual(vocabulary, expected_vocabulary)
            self.assertIn("Physical Therapy / Core Stability", vocabulary["categories"])
            self.assertIn("Kettlebell", vocabulary["equipment"])

    def test_legacy_commands_are_not_available(self) -> None:
        for command in ("workouts", "exercises", "show"):
            completed = subprocess.run(
                [sys.executable, str(ROOT / "workoutbuddy.py"), command],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 2, command)

    def run_cli(self, database: Path, *arguments: str) -> list[dict[str, object]]:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "workoutbuddy.py"),
                "--db",
                str(database),
                *arguments,
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(completed.stdout)

    def run_cli_object(self, database: Path, *arguments: str) -> dict[str, list[str]]:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "workoutbuddy.py"),
                "--db",
                str(database),
                *arguments,
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(completed.stdout)


if __name__ == "__main__":
    unittest.main()
