"""Explicit registry. No filesystem discovery or domain-specific imports in the engine."""

from . import labor_rights, nlp

LOADERS = {"nlp": nlp.dataset, "labor_rights": labor_rights.dataset}
