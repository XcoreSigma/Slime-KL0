import unittest

from slime_kl0.audit.layerwise import summarize_layers


class LayerwiseTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "request_mapping": {"r": 0},
            "max_hidden_diff": 0,
            "layers": {
                str(i): {"tokens": 3, "numel": 12, "max_abs": 0.0, "mean_abs": 0.0}
                for i in reversed(range(6))
            },
        }

    def test_first_differing_layer_in_execution_order(self):
        self.assertTrue(summarize_layers(self.report, expected_layers=6)["zero_abs"])
        for i in (4, 2):
            self.report["layers"][str(i)].update(max_abs=1e-8, mean_abs=1e-9)
        self.assertEqual(summarize_layers(self.report, expected_layers=6)["first_differing_layer"], 2)

    def test_invalid_or_missing_layers(self):
        for change in (
            {"tokens": 0},
            {"tokens": 2},
            {"numel": 0},
            {"max_abs": float("nan")},
            {"mean_abs": -1.0},
        ):
            with self.assertRaises(ValueError):
                report = self.report | {
                    "layers": self.report["layers"] | {"1": self.report["layers"]["1"] | change}
                }
                summarize_layers(report, expected_layers=6)
        del self.report["layers"]["5"]
        with self.assertRaises(ValueError):
            summarize_layers(self.report, expected_layers=6)
