import os

from neo4j import GraphDatabase


d = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
)
s = d.session()

# Check Transformer node
print("=== Transformer node ===")
r = s.run("MATCH (n) WHERE n.name = 'Transformer' RETURN n.name AS name, n.description AS desc, labels(n)[0] AS type")
for x in r:
    print(f"  Name: {x['name']}, Type: {x['type']}")
    print(f"  Desc: {x['desc']}")

print("\n=== Transformer relations ===")
r = s.run("MATCH (n {name: 'Transformer'})-[r]-(m) RETURN type(r) as rel, m.name as target LIMIT 20")
for x in r:
    print(f"  [{x['rel']}] -> {x['target']}")

print("\n=== Final Stats ===")
r = s.run("MATCH (n) RETURN count(n) AS nodes")
print(f"  Total nodes: {r.single()['nodes']}")
r = s.run("MATCH ()-[r]->() RETURN count(r) AS rels")
print(f"  Total relations: {r.single()['rels']}")

d.close()
