"""Resolve Where within a pinned legal text, independently of the event place."""

import re

from graphmind.knowledge import Node

_CN = "一二三四五六七八九十百零〇"
_ARTICLE = re.compile(rf"(第[{_CN}]+条)(第[{_CN}]+款)?")
_ITEM = re.compile(rf"[（(]([{_CN}]+)[）)]")
_SUBITEM = re.compile(r"([1-9][0-9]?)[.．、](?![0-9])")


def _numeral(n: int) -> str:
    # Reject out-of-range structural guesses. The snapshot has at most 15 lines per article.
    if not 1 <= n <= 99:
        return ""
    digits = "零一二三四五六七八九"
    tens, units = divmod(n, 10)
    return (
        (digits[tens] if tens > 1 else "")
        + ("十" if tens else "")
        + (digits[units] if units else "")
    )


def _within(text: str, start: int, end: int) -> dict[str, str]:
    """Use only validated line boundaries in the normalized mirror.

    The loader joins source lines with spaces. A list introduction and its
    numbered items belong to one paragraph. A quoted range can span items;
    keep just the levels shared by the entire range.
    """
    lines = list(re.finditer(r"\S+", text))
    if not lines or len(lines) > 99:
        return {}
    paragraph = item = subitem = 0
    paths = []
    previous = ""
    for line in lines:
        body = line[0]
        if match := _ITEM.match(body):
            if not previous.endswith(("：", ":", "；", ";")) or match[1] != _numeral(
                item + 1
            ):
                return {}
            item += 1
            subitem = 0
        elif match := _SUBITEM.match(body):
            if (
                not item
                or not previous.endswith(("：", ":", "；", ";"))
                or int(match[1]) != subitem + 1
            ):
                return {}
            subitem += 1
        elif not previous or previous.endswith("。"):
            paragraph += 1
            item = subitem = 0
        else:
            # A wrapped sentence, unnumbered enumeration or uncertain separator.
            return {}
        if line.start() < end and start < line.end():
            paths.append((paragraph, item, subitem))
        previous = body
    if not paths:
        return {}
    position = {}
    for depth, (key, suffix) in enumerate(
        (("paragraph", "款"), ("item", "项"), ("subitem", "目"))
    ):
        values = {p[depth] for p in paths}
        if len(values) != 1 or 0 in values:
            break
        if depth or paragraph > 1:
            position[key] = f"第{_numeral(paths[0][depth])}{suffix}"
    return position


def locate(node: Node, quote: str = "") -> dict[str, str]:
    """Only narrow a source locator when the quote matches exactly once.

    Offsets are half-open Python character indices in node.description, never
    page numbers or byte offsets in a PDF. No reference to another article in
    the body can change the containing document.
    """
    if node.kind not in {"Article", "Annex"} or len(node.sources) != 1:
        return {}
    source = node.sources[0]
    props = dict(node.properties)
    title, sep, tail = source.locator.rpartition("》")
    if not sep or not title.startswith("《") or not title[1:]:
        return {}
    result = {
        "document": title[1:],
        "locator": source.locator,
        "url": source.document,
        "version": source.version,
    }
    for key in ("chapter", "section"):
        if props.get(key):
            result[key] = props[key]

    if node.kind == "Annex":
        result["annex"] = tail
    else:
        match = _ARTICLE.fullmatch(tail)
        if not match or match[1] != props.get("label"):
            return {}
        result["article"] = match[1]
        if match[2]:
            # A filtered body can begin at a later paragraph. Preserve its source.
            result["paragraph"] = match[2]

    text = node.description
    if not quote.strip():
        return result
    start = text.find(quote)
    if start < 0 or start != text.rfind(quote):
        return result
    end = start + len(quote)
    result.update(start=str(start), end=str(end))
    if node.kind == "Article" and "paragraph" not in result:
        levels = _within(text, start, end)
        result.update(levels)
        result["locator"] += "".join(levels.values())
    return result
