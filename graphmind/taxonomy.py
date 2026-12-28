"""A dimension is a root, a path is a relation type, and a binding is an instance."""

from dataclasses import dataclass

DIMENSIONS = ("Who", "What", "When", "Where", "Why", "How")
Path = tuple[str, str, str]


@dataclass(frozen=True)
class Binding:
    dimension: str
    category: str
    kind: str
    scope: str
    subject: str
    target: str
    value: str
    # Two different rule branches may cite different passages of the same source.
    branch: str = ""
    action: str = ""
    locator: str = ""


class Taxonomy:
    def __init__(self, paths):
        # Preserve declared order, e.g. file, chapter, article and item.
        self.paths = tuple(dict.fromkeys(paths))
        for dimension, category, kind in self.paths:
            if dimension not in DIMENSIONS or not category.strip() or not kind.strip():
                raise ValueError("bad classification path")

    def tree(self):
        tree = {root: {} for root in DIMENSIONS}
        for dimension, category, kind in self.paths:
            tree[dimension].setdefault(category, []).append(kind)
        return tree

    def bind(
        self,
        path: Path,
        scope,
        subject,
        value,
        *,
        target="",
        branch="",
        action="",
        locator="",
    ):
        if path not in self.paths:
            raise ValueError(f"unregistered relation type: {path}")
        if not subject or not scope or not isinstance(value, str) or not value.strip():
            raise ValueError(
                "a relation must have a source, context and concrete value"
            )
        return Binding(*path, scope, subject, target, value, branch, action, locator)


def expand(
    bindings,
    dimension,
    category=None,
    kind=None,
    *,
    scope=None,
    subject=None,
    branch=None,
    action=None,
):
    """Filter a prefix of the tree without collapsing roles across different contexts."""
    if dimension not in DIMENSIONS or (kind and not category):
        raise ValueError("expand dimension before category and kind")
    return tuple(
        b
        for b in bindings
        if b.dimension == dimension
        and (category is None or b.category == category)
        and (kind is None or b.kind == kind)
        and (scope is None or b.scope == scope)
        and (subject is None or b.subject == subject)
        and (branch is None or b.branch == branch)
        and (action is None or b.action == action)
    )
