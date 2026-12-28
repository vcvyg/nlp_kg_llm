"""Explicit registry. No filesystem discovery or domain-specific imports in the engine."""

from . import (
    labor_demo,
    labor_dialogue,
    labor_ontology,
    labor_prompts,
    labor_rights,
    labor_search,
    labor_semantics,
    labor_taxonomy,
    nlp,
)

LOADERS = {"nlp": nlp.dataset, "labor_rights": labor_rights.dataset}

# Dialogue and event modeling are opt-in. A lookup-only domain has no policy.
POLICIES = {"labor_rights": labor_dialogue.LaborPolicy}

CONTROLS = {"labor_rights": labor_dialogue.controls}
RETRIEVERS = {"labor_rights": labor_search.make_retriever}
# Optional static reports are isolated from live ranking.
REPORTS = {"labor_rights": "labor_results.json"}
COMPARISONS = {"labor_rights": "ranking_results.json"}
PROMPTS = {"labor_rights": labor_prompts.prompts}

# The presentation can be changed without altering either server.
DEMO = labor_demo
DIALOGUE_REPORTS = {"labor_rights": "dialogue_results.json"}
INTENT_REPORTS = {"labor_rights": "intent_results.json"}
RULE_POLICIES = {"labor_rights": labor_dialogue.RULE_POLICIES}
TAXONOMIES = {"labor_rights": labor_taxonomy.TAXONOMY}
ENRICHERS = {"labor_rights": labor_semantics}
ONTOLOGIES = {"labor_rights": labor_ontology.ONTOLOGY}
