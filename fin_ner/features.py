import re


HAS_DIGIT = re.compile(r"\d")


def word_shape(token: str) -> str:
    shape_chars: list[str] = []
    for ch in token:
        if ch.isupper():
            shape_chars.append("X")
        elif ch.islower():
            shape_chars.append("x")
        elif ch.isdigit():
            shape_chars.append("d")
        else:
            shape_chars.append(ch)
    return "".join(shape_chars)


def token_features(tokens: list[str], idx: int) -> dict[str, object]:
    token = tokens[idx]
    prev_token = tokens[idx - 1] if idx > 0 else "<START>"
    next_token = tokens[idx + 1] if idx < len(tokens) - 1 else "<END>"

    return {
        "bias": 1.0,
        "token.lower": token.lower(),
        "token.is_upper": token.isupper(),
        "token.is_title": token.istitle(),
        "token.is_digit": token.isdigit(),
        "token.has_digit": bool(HAS_DIGIT.search(token)),
        "token.has_dollar": "$" in token,
        "token.has_percent": "%" in token,
        "token.prefix2": token[:2],
        "token.prefix3": token[:3],
        "token.suffix2": token[-2:],
        "token.suffix3": token[-3:],
        "token.shape": word_shape(token),
        "prev.lower": prev_token.lower(),
        "prev.is_upper": prev_token.isupper(),
        "next.lower": next_token.lower(),
        "next.is_upper": next_token.isupper(),
    }

