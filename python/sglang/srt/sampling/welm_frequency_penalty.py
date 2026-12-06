"""Request-slot weighted frequency counts for the optional WeLM service patch."""

import json
import os

import torch


def _read_int_env(name: str, minimum: int):
    value = os.environ.get(name, "")
    if not value:
        return None
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _read_exclude_tokens():
    value = os.environ.get("FREQUENCY_PENALTY_EXCLUDE_TOKENS", "")
    if not value:
        return []
    try:
        tokens = json.loads(value)
    except ValueError as exc:
        raise ValueError(
            "FREQUENCY_PENALTY_EXCLUDE_TOKENS must be a JSON list of token IDs"
        ) from exc
    if not isinstance(tokens, list) or any(
        type(token) is not int or token < 0 for token in tokens
    ):
        raise ValueError(
            "FREQUENCY_PENALTY_EXCLUDE_TOKENS must be a JSON list of nonnegative integers"
        )
    return tokens


class WelmFrequencyPenalty:
    def __init__(self, vocab_size, device):
        self.start = _read_int_env("FREQUENCY_PENALTY_FACTOR_START", minimum=0)
        self.offset = _read_int_env("FREQUENCY_PENALTY_FACTOR_OFFSET", minimum=1)
        self.weighted = self.start is not None and self.offset is not None
        self.counts = None
        self.mask = None
        excluded = [i for i in _read_exclude_tokens() if i < vocab_size]
        if excluded:
            mask = torch.ones(vocab_size, dtype=torch.bool, device="cpu")
            mask[excluded] = False
            self.mask = mask.to(device)

    def factor(self, age):
        return (age - self.start).clamp_min(0) // self.offset + 1

    def resize(self, counts):
        if not self.weighted:
            return
        old = self.counts
        self.counts = torch.zeros_like(counts)
        if old is not None:
            self.counts[: old.shape[0]].copy_(old)

    def reset(self, indices):
        if self.counts is not None:
            self.counts.index_fill_(0, indices, 0)

    def commit(self, indices, tokens, counted, prior_lens):
        if self.counts is None:
            return
        age = prior_lens[:, None] + counted.cumsum(dim=1, dtype=torch.int32)
        weights = (self.factor(age) * counted).int()
        if tokens.shape[1] == 1:
            self.counts[indices, tokens.view(-1)] += weights.view(-1)
        else:
            self.counts.index_put_(
                (indices[:, None].expand_as(tokens).reshape(-1), tokens.reshape(-1)),
                weights.reshape(-1),
                accumulate=True,
            )

    def for_logits(self, indices, raw):
        counts = raw if self.counts is None else self.counts[indices]
        return counts if self.mask is None else counts * self.mask

    def for_verify(self, indices, raw, final_lens, parents, tokens, valid, width):
        if self.counts is None:
            return self.for_logits(indices, raw)
        counts = self.counts[indices].repeat_interleave(width, dim=0)
        age = final_lens.clone()
        rows = torch.arange(counts.shape[0], device=raw.device)
        node = torch.arange(width, device=raw.device).expand_as(tokens)
        for _ in range(width):
            parent = parents.gather(1, node)
            counted = ((parent >= 0) & valid.gather(1, node)).reshape(-1)
            counts.index_put_(
                (rows, tokens.gather(1, node).reshape(-1)),
                (self.factor(age) * counted).int(),
                accumulate=True,
            )
            age -= counted.to(age.dtype)
            node = torch.where(parent >= 0, parent, node)
        return counts if self.mask is None else counts * self.mask
