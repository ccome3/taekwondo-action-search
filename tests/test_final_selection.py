import unittest

from scripts.validate_frozen_experiments import choose_by_metrics


class FinalSelectionTests(unittest.TestCase):
    def test_secondary_cannot_override_primary(self):
        rows = [{"id": "first", "f1": .7, "event": .1}, {"id": "second", "f1": .699, "event": .99}]
        self.assertEqual(choose_by_metrics(rows, "f1", "event")["id"], "first")

    def test_only_numerical_ties_use_secondary(self):
        rows = [{"id": "first", "f1": .7, "event": .1}, {"id": "second", "f1": .7 - 1e-10, "event": .5}]
        self.assertEqual(choose_by_metrics(rows, "f1", "event")["id"], "second")

    def test_final_tie_uses_predeclared_order(self):
        rows = [{"seed": 42, "f1": .7, "event": .5}, {"seed": 2026, "f1": .7, "event": .5}]
        self.assertEqual(choose_by_metrics(rows, "f1", "event")["seed"], 42)


if __name__ == "__main__":
    unittest.main()
