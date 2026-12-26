"""Explicit registry. No filesystem discovery or domain-specific imports in the engine."""

from . import labor_rights, nlp

LOADERS = {"nlp": nlp.dataset, "labor_rights": labor_rights.dataset}

# Dialogue and event modeling are opt-in. A lookup-only domain has no policy.
POLICIES = {"labor_rights": labor_rights.ContractPolicy}
