import unittest
from types import SimpleNamespace

from slime_kl0.models.glm53_flash import graph_layout


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.attn = SimpleNamespace(
            KimiDeltaAttention=type("KDA", (), {}), NopeDSAttention=type("DSA", (), {})
        )
        self.layers = [
            SimpleNamespace(self_attention=self.attn.KimiDeltaAttention(), mlp=object()) for _ in range(3)
        ]
        self.layers.append(
            SimpleNamespace(self_attention=self.attn.NopeDSAttention(), mlp=SimpleNamespace(router=object()))
        )

    def test_supported_layout(self):
        self.assertEqual(graph_layout(self.layers, self.attn), (True, True, True, False))

    def test_incompatible_layouts_fail_before_capture(self):
        for layers in (self.layers[:3], self.layers[::-1], self.layers * 2):
            with self.assertRaises(ValueError):
                graph_layout(layers, self.attn)
        self.layers[2].mlp = self.layers[3].mlp
        with self.assertRaisesRegex(ValueError, "MoE"):
            graph_layout(self.layers, self.attn)
