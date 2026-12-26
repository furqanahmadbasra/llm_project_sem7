"""Display-only handling of observed Qalam end-of-turn artifacts."""

# Only match a single observed Qwen token between sentence punctuation and
# the complete newline + end-of-text sequence. Never trim arbitrary Unicode.
_ENDINGS = {83699: "FilterWhere", 151450: "핮", 128: "\ufffd", 65922: " norge"}


def decode_answer(tokenizer, token_ids):
    """Retain the original generation and grade the uncorrected visible text."""
    ids = list(token_ids)
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    response = tokenizer.decode(ids, skip_special_tokens=True).strip()
    display = response
    artifact = None
    if len(ids) >= 4 and ids[-2:] == [198, 151643]:
        marker = _ENDINGS.get(ids[-3])
        if marker and raw.endswith(marker + "\n<|endoftext|>"):
            prefix = tokenizer.decode(ids[:-3], skip_special_tokens=True).strip()
            if prefix.endswith((".", "۔", "!", "?", "؟")) and response == prefix + marker:
                display = prefix
                artifact = ids[-3]
    return dict(raw_response=raw, response=response, display_response=display,
                trailing_artifact_id=artifact)


def ambiguous_end(scores, end_id):
    """Demo heuristic for the diffuse distribution seen at Qalam turn ends."""
    import math
    import torch

    best = scores.amax(dim=-1)
    near_end = best - scores[:, end_id] <= math.log(2)
    diffuse = best - torch.logsumexp(scores.float(), dim=-1) < math.log(0.001)
    return near_end & diffuse


class ChatEndProcessor:
    """Prefer ChatML end only at ambiguous boundaries in the interactive demo."""

    def __init__(self, end_id):
        self.end_id = end_id

    def __call__(self, input_ids, scores):
        import torch

        stop = ambiguous_end(scores, self.end_id)
        scores.masked_fill_(stop[:, None], -torch.inf)
        scores[:, self.end_id].masked_fill_(stop, 0.0)
        return scores
