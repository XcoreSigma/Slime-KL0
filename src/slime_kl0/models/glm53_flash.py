"""Validate the decoder schedule before allocating CUDA graph state."""

from collections.abc import Sequence


def graph_layout(layers: Sequence, attention_module) -> tuple[bool, ...]:
    """The static segments implement three dense KDA blocks and one DSA/MoE block."""
    if len(layers) != 4:
        raise ValueError("GLM-5.3-Flash graph decode requires exactly four layers")
    kda = tuple(isinstance(layer.self_attention, attention_module.KimiDeltaAttention) for layer in layers)
    if kda != (True, True, True, False) or not isinstance(
        layers[3].self_attention, attention_module.NopeDSAttention
    ):
        raise ValueError("graph decode requires KDA, KDA, KDA, DSA in that order")
    # The last MoE dispatch runs outside graph capture. Inspect the router
    # rather than relying on a specific name for dense MLP implementations.
    routed = tuple(hasattr(layer.mlp, "router") for layer in layers)
    if routed != (False, False, False, True):
        raise ValueError("graph decode requires dense MLPs on layers 0–2 and MoE on layer 3")
    return kda
