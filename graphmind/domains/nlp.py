"""Read the curated records, never the demonstration generator's synthetic edges."""

from graphmind.knowledge import Dataset, Entity, Relation, Source, digest


def dataset() -> Dataset:
    from nlp_knowledge_base import ENTITIES, RELATIONS

    version = digest([ENTITIES, RELATIONS])

    def source(locator):
        return Source("nlp_knowledge_base.py", version, locator)

    entities = tuple(
        Entity(
            row["name"],
            row["type"],
            row["description"],
            source(f"ENTITIES[{i}]"),
            tuple(row.get("aliases", "").split(",")),
            tuple(
                (field, row.get(field, "")) for field in ("formula", "characteristics")
            ),
        )
        for i, row in enumerate(ENTITIES)
    )
    relations = tuple(
        Relation(
            row["source"], row["relation"], row["target"], source(f"RELATIONS[{i}]")
        )
        for i, row in enumerate(RELATIONS)
    )
    return Dataset(
        "nlp",
        "1",
        frozenset(
            [
                "Concept",
                "Model",
                "Task",
                "Dataset",
                "Organization",
                "Researcher",
                "Framework",
                "Publication",
                "Event",
                "Milestone",
                "Metric",
            ]
        ),
        frozenset(
            [
                "EVOLVED_FROM",
                "DEVELOPED_BY",
                "APPLIED_TO",
                "CONTAINS",
                "USES",
                "TRAINED_ON",
                "PUBLISHED_BY",
                "IS_PART_OF",
                "PREREQUISITE_OF",
                "RELATED_TO",
                "INVENTED_BY",
                "BASED_ON",
                "USED_IN",
                "EVOLVED_TO",
                "DEVELOPED",
                "SUPPORTS",
                "EVALUATED_BY",
                "WORKS_FOR",
                "BENCHMARKS",
            ]
        ),
        entities,
        relations,
    )
