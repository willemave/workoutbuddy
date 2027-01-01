from __future__ import annotations

import json
import re
import sqlite3
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/motion"))

from motion_pack import index  # noqa: E402

LOCALES = ("es", "fr", "de", "it", "pt-BR", "ja", "ko")
CATALOG_DIR = ROOT / "ios/WorkoutBuddy/Resources/CatalogLocalizations"
CORE_RES = ROOT / "ios/WorkoutCore/Sources/WorkoutCore/Resources"
APP_RES = ROOT / "ios/WorkoutBuddy/Resources"
DAY_PLAN = ROOT / "ios/WorkoutCore/Sources/WorkoutCore/DayPlan.swift"
LISTINGS_PATH = ROOT / "docs/app-store-listings-localized.json"
FORMAT = re.compile(r"%(?:\d+\$)?(@|lld|ld|d|f)")  # specifier types; positions may reorder


def expected_inventory() -> dict[str, set[str]]:
    tracks = index((CORE_RES / "MotionsPack.bin").read_bytes())
    all_motion_ids = set(tracks.keys())

    motion_cues = {
        c.strip()
        for entry, _ in tracks.values()
        for c in (entry.get("cues") or [])
        if c and c.strip()
    }

    bundled = json.loads((CORE_RES / "BundledGenerationRules.json").read_bytes())
    bundled_list = bundled["rules"] if isinstance(bundled, dict) else bundled
    day_rules = json.loads((CORE_RES / "DayRules.json").read_bytes())
    gen_rules = json.loads((APP_RES / "generation_rules.json").read_bytes())

    rule_cues = {
        r["cue"].strip()
        for r in list(day_rules) + list(bundled_list)
        if r.get("cue") and r["cue"].strip()
    }

    # Extract warmup cues from WarmupGenerator.make in DayPlan.swift
    dp_text = DAY_PLAN.read_text()
    warmup_section = dp_text.split("enum WarmupGenerator")[1].split("struct DayPlan")[0]
    warmup_cues = set(re.findall(r'add\([^)]+,\s*"([^"]+)"\)', warmup_section))

    con = sqlite3.connect(APP_RES / "exercise_catalog.sqlite")
    cur = con.cursor()
    facets = {
        row[0]
        for row in cur.execute("SELECT slug FROM facet_values").fetchall()
    }
    con.close()

    return {
        "exercises": all_motion_ids,
        "equipment": set(gen_rules["equipmentVocabulary"]),
        "exclusionTags": set(gen_rules["exclusionTags"]),
        "facets": facets,
        "motionCues": motion_cues | rule_cues | warmup_cues,
    }


class CatalogLocalizationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.expected = expected_inventory()

    def test_all_locale_overlays_complete_and_valid(self) -> None:
        for locale in LOCALES:
            path = CATALOG_DIR / f"{locale}.json"
            with self.subTest(locale=locale):
                self.assertTrue(path.is_file(), f"Missing {path}")
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["locale"], locale)

                ex = data["exercises"]
                self.assertEqual(set(ex.keys()), self.expected["exercises"])
                for eid, entry in ex.items():
                    self.assertTrue(entry["name"].strip(), f"{locale}: empty name for {eid}")
                    desc = (entry.get("description") or "").strip()
                    self.assertTrue(desc, f"{locale}: empty description for {eid}")
                    self.assertNotIn("{", desc, f"{locale}: leaked placeholder in {eid}")
                    self.assertNotIn("}", desc, f"{locale}: leaked placeholder in {eid}")
                    for alias in entry.get("aliases") or []:
                        self.assertTrue(alias.strip(), f"{locale}: empty alias for {eid}")

                for field in ("equipment", "exclusionTags", "facets"):
                    self.assertEqual(set(data[field].keys()), self.expected[field], f"{locale}: {field} mismatch")
                    for k, v in data[field].items():
                        self.assertTrue(v.strip(), f"{locale}: empty {field}[{k}]")

                mc = data["motionCues"]
                missing_cues = self.expected["motionCues"] - set(mc.keys())
                self.assertEqual(missing_cues, set(), f"{locale}: missing {len(missing_cues)} cues, e.g. {sorted(missing_cues)[:5]}")
                for k, v in mc.items():
                    self.assertTrue(v.strip(), f"{locale}: empty motionCues[{k}]")
                    self.assertEqual(sorted(FORMAT.findall(k)), sorted(FORMAT.findall(v)), f"{locale}: format specifiers differ in {k!r}")

    def test_localized_app_store_listings_within_apple_limits(self) -> None:
        self.assertTrue(LISTINGS_PATH.is_file(), f"Missing {LISTINGS_PATH}")
        listings = json.loads(LISTINGS_PATH.read_text(encoding="utf-8"))
        expected_storefronts = {"es-ES", "es-MX", "fr-FR", "fr-CA", "de-DE", "it", "pt-BR", "ja", "ko"}
        self.assertEqual(set(listings.keys()), expected_storefronts)
        for code, row in listings.items():
            with self.subTest(storefront=code):
                self.assertLessEqual(len(row["name"]), 30)
                self.assertLessEqual(len(row["subtitle"]), 30)
                self.assertLessEqual(len(row["promotionalText"]), 170)
                self.assertLessEqual(len(row["keywords"]), 100)
                self.assertLessEqual(len(row["description"]), 4000)
                for field in ("name", "subtitle", "promotionalText", "keywords", "description"):
                    self.assertTrue(row[field].strip())


    def test_ui_strings_keep_placeholders_and_edge_spaces(self) -> None:
        # Concatenated Text pieces rely on edge spaces, and a lost %@ crashes formatting or drops a value.
        strings = json.loads((APP_RES.parent / "Localizable.xcstrings").read_text(encoding="utf-8"))["strings"]
        for key, entry in strings.items():
            localizations = entry.get("localizations", {})
            for locale in LOCALES:
                unit = localizations.get(locale, {}).get("stringUnit")
                if unit is None:
                    continue
                with self.subTest(key=key, locale=locale):
                    value = unit["value"]
                    self.assertEqual(sorted(FORMAT.findall(key)), sorted(FORMAT.findall(value)))
                    self.assertEqual(key[: len(key) - len(key.lstrip())], value[: len(value) - len(value.lstrip())])
                    self.assertEqual(key[len(key.rstrip()):], value[len(value.rstrip()):])


if __name__ == "__main__":
    unittest.main()
