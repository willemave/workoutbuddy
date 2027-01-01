import unittest

from catalog_coverage import Move, Routine, coverage


class CoverageTests(unittest.TestCase):
    def test_slots_and_finished_routines(self):
        press = Move(id="press", label="Press")
        row = Move(id="row", label="Row")
        routines = [
            Routine(id="empty", moves=[]),
            Routine(id="single", moves=[press]),
            Routine(id="pair", moves=[row, press, Move(id="row", label="Row L")]),
            Routine(id="other", moves=[row, row, Move(id="step", label="Step")]),
        ]
        totals, gaps = coverage(routines, {"press"})
        self.assertEqual(totals, dict(empty=1, routines=3, complete=1, multi=2,
                                      complete_multi=0, slots=7, matched=2))
        self.assertEqual(gaps[0], dict(id="row", completes_multi=1, multi=2, slots=4,
                                      labels={"Row": 3, "Row L": 1}))
        filled, remaining = coverage(routines, {"press", "row"})
        self.assertEqual(filled["complete_multi"], 1)
        self.assertEqual([gap["id"] for gap in remaining], ["step"])

    def test_repeated_routine_is_not_double_counted(self):
        row = Routine(id="same", moves=[Move(id="step", label="Step")])
        with self.assertRaisesRegex(ValueError, "Duplicate routine"):
            coverage([row, row], {"step"})
