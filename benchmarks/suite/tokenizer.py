"""JSON-like tokenizer benchmark exercising unions and exceptions."""

from __future__ import annotations


class TokenError(ValueError):
    pass


def parse_tokens(text: str, repeats: int) -> int:
    parts = text.split()
    score = 0
    for _r in range(repeats):
        for p in parts:
            tok: int | str = _parse_one(p)
            if isinstance(tok, int):
                score += tok
            else:
                score += len(tok)
    return score


def _parse_one(raw: str) -> int | str:
    if not raw:
        raise TokenError("empty token")
    if raw.isdigit():
        return int(raw)
    return raw
