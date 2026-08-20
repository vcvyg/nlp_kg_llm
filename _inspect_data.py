# -*- coding: utf-8 -*-
import csv
import sys
import collections

sys.stdout.reconfigure(encoding='utf-8')

# === Inspect entities ===
with open('data/nlp_entities.csv', 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    entity_rows = list(reader)

print("="*60)
print(f"ENTITIES: {len(entity_rows)-1} total")
print(f"Headers: {entity_rows[0]}")
print("-"*60)
print("Sample entities (first 10):")
for row in entity_rows[1:11]:
    print(f"  {row}")

# Count entity types
type_idx = entity_rows[0].index('type') if 'type' in entity_rows[0] else 1
type_counts = collections.Counter(row[type_idx] for row in entity_rows[1:])
print("\nEntity type distribution:")
for t, c in type_counts.most_common():
    print(f"  {t}: {c}")

# Check for empty descriptions
desc_idx = entity_rows[0].index('description') if 'description' in entity_rows[0] else 2
empty_desc = sum(1 for row in entity_rows[1:] if len(row) <= desc_idx or not row[desc_idx].strip())
print(f"\nEntities with empty description: {empty_desc}/{len(entity_rows)-1}")

print("\n" + "="*60)

# === Inspect relations ===
with open('data/nlp_relations.csv', 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    relation_rows = list(reader)

print(f"RELATIONS: {len(relation_rows)-1} total")
print(f"Headers: {relation_rows[0]}")
print("-"*60)
print("Sample relations (first 15):")
for row in relation_rows[1:16]:
    print(f"  {row}")

# Count relation types
rel_idx = relation_rows[0].index('relation') if 'relation' in relation_rows[0] else 1
rel_counts = collections.Counter(row[rel_idx] for row in relation_rows[1:])
print("\nRelation type distribution:")
for t, c in rel_counts.most_common():
    print(f"  {t}: {c}")

# Check for entity coverage in relations
entity_names = set(row[0] for row in entity_rows[1:])
rel_sources = set(row[0] for row in relation_rows[1:])
rel_targets = set(row[2] for row in relation_rows[1:] if len(row) > 2)
rel_entities = rel_sources | rel_targets

orphan_entities = entity_names - rel_entities
unknown_in_rels = rel_entities - entity_names

print(f"\nEntity coverage analysis:")
print(f"  Unique entities: {len(entity_names)}")
print(f"  Entities used in relations: {len(rel_entities & entity_names)}")
print(f"  Orphan entities (no relations): {len(orphan_entities)}")
if orphan_entities:
    print(f"  Sample orphans: {list(orphan_entities)[:20]}")
print(f"  Unknown entities in relations (not in entity list): {len(unknown_in_rels)}")
if unknown_in_rels:
    print(f"  Sample unknowns: {list(unknown_in_rels)[:20]}")

# Check for duplicate relations
rel_tuples = [(row[0], row[1], row[2]) for row in relation_rows[1:] if len(row) >= 3]
dup_count = len(rel_tuples) - len(set(rel_tuples))
print(f"\n  Duplicate relations: {dup_count}")

# Check for self-referencing relations
self_refs = [(s, r, t) for s, r, t in rel_tuples if s == t]
print(f"  Self-referencing relations: {len(self_refs)}")
if self_refs:
    print(f"  Sample self-refs: {self_refs[:10]}")
