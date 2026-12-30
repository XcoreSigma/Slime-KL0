"""Read a completed non-streaming SGLang response from slime's existing engine."""

from collections.abc import Mapping, Sequence

from ...audit import Trace


def from_response(
    response: Mapping, *, request_id: str, prompt_tokens: Sequence[int]
) -> Trace:
    """Use the original SGLang output_token_logprobs entries, in generation order."""
    meta = response.get("meta_info")
    if not isinstance(meta, Mapping):
        raise ValueError("missing SGLang meta_info")
    version = meta.get("weight_version")
    if type(version) not in (int, str):
        raise ValueError("missing SGLang weight_version")
    pairs = meta.get("output_token_logprobs")
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError("request SGLang output_token_logprobs with return_logprob=True")
    if any(not isinstance(p, (tuple, list)) or len(p) < 2 for p in pairs):
        raise ValueError("expected SGLang (logprob, token_id, ...) entries")
    tokens = tuple(p[1] for p in pairs)
    if "output_ids" in response and tuple(response["output_ids"]) != tokens:
        raise ValueError("SGLang token IDs do not match logprob entries")
    return Trace(request_id, str(version), (*prompt_tokens, *tokens), tuple(p[0] for p in pairs))
