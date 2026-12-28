"""Optional sentence-level enrichment for the pinned labor snapshot."""

import re

from . import labor_actions, labor_actors, labor_measures, labor_norms
from .labor_locations import locate
from .labor_provisions import reviewed_key

domain = "labor_rights"
_RULES = (labor_actors, labor_actions, labor_norms, labor_measures)
CATEGORIES = tuple(path for module in _RULES for path in module.CATEGORIES)
links = labor_actions.links


def select(node):
    return node.kind in {"Article", "Annex"}


def metadata(node):
    pos = locate(node)
    return pos["document"], bool(reviewed_key(node))


def segments(node):
    # Normalized source lines are authoritative. Never borrow a predicate across
    # a numbered list. Keep the exact lead-in as context, not as another match.
    lead = None
    for line in re.finditer(r"\S+", node.description):
        position = locate(node, line[0])
        numbered = re.match(
            r"[（(][一二三四五六七八九十百]+[）)]|\d+[.．、](?!\d)", line[0]
        )
        if not numbered:
            lead = None
        for part in re.finditer(r"[^。；;]+", line[0]):
            start = line.start() + part.start()
            yield start, start + len(part[0]), position["locator"], lead
            if part[0].endswith(("：", ":")) and not numbered:
                lead = start


def find(text):
    for module in _RULES:
        yield from module.find(text)
