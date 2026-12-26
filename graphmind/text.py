"""GraphMind 2.0 weighted character n-grams, independent of storage and domain."""

import re


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    raw_tokens = re.findall(
        r"[A-Za-z0-9][A-Za-z0-9\-\+_\.]*|[\u4e00-\u9fff]+", text.lower()
    )
    tokens: list[str] = []
    cjk_stop_chars = set("\u7684\u4e86\u5417\u5462\u554a\u5427")
    for token in raw_tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            if len(token) == 1:
                if token not in cjk_stop_chars:
                    tokens.append(token)
                continue
            tokens.append(token)
            for n in (2, 3):
                if len(token) >= n:
                    tokens.extend(token[i : i + n] for i in range(len(token) - n + 1))
        else:
            tokens.append(token)
            for piece in re.split(r"[\-\+_\.]+", token):
                if piece and piece != token:
                    tokens.append(piece)
    return tokens


def vectorize(text: str) -> dict[str, float]:
    vector: dict[str, float] = {}
    for token in tokenize(text):
        weight = 1.0
        if re.fullmatch(r"[\u4e00-\u9fff]{2,3}", token):
            weight = 1.4
        elif re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-\+_\.]*", token):
            weight = 1.2
        vector[token] = vector.get(token, 0.0) + weight
    return vector


def cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    dot = sum(v1.get(key, 0.0) * v2.get(key, 0.0) for key in set(v1) | set(v2))
    norm1 = sum(value * value for value in v1.values()) ** 0.5
    norm2 = sum(value * value for value in v2.values()) ** 0.5
    if not norm1 or not norm2:
        return 0.0
    return dot / (norm1 * norm2)
