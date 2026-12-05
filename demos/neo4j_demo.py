"""Part 2 demo: load the Fernway graph into Neo4j the right way, then query it with Cypher.

Uses the graph from Exercise 1 (solutions/exercise1/graph_rag.py, cached extraction).

Setup (once, before class):
  pip install neo4j
  A free Neo4j Aura instance (console.neo4j.io), or Docker:
    docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/workshop123 neo4j:5
  export NEO4J_URI=neo4j+s://<id>.databases.neo4j.io     # Docker: bolt://localhost:7687
  export NEO4J_USERNAME=neo4j NEO4J_PASSWORD=...

Run:
  python -m demos.neo4j_demo            # constraints, load twice (MERGE), validate, query
  python -m demos.neo4j_demo --print    # print the Cypher only, no database needed
  python -m demos.neo4j_demo --reset    # delete everything first (demo database only)
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from datetime import datetime, timezone

from common.data import load_corpus
from solutions.exercise1.graph_rag import ENTITY_TYPES, RELATIONS, GraphRAG

# Label and relationship names can't be query parameters in Cypher, so they're inserted into the
# query text. They only ever come from the schema whitelists above, never from model output.

CONSTRAINT = "CREATE CONSTRAINT {key} IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"

LOAD_NODES = """UNWIND $names AS name
MERGE (n:{label} {{name: name}})"""

LOAD_RELS = """UNWIND $rows AS row
MATCH (a:{s_label} {{name: row.a}})
MATCH (b:{o_label} {{name: row.b}})
MERGE (a)-[r:{rel}]->(b)
SET r.sources = row.sources, r.loaded_at = $loaded_at"""

COUNT_LABELS = "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS n ORDER BY label"
COUNT_RELS = "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n ORDER BY type"
ORPHANS = "MATCH (n) WHERE NOT (n)--() RETURN count(n) AS orphans"
UNKNOWN_TYPES = "MATCH ()-[r]->() WHERE NOT type(r) IN $allowed RETURN count(r) AS unknown"

QUERIES = [
    ("Q1 Which teams own services that depend on auth?",
     """MATCH (t:Team)-[:OWNS]->(s:Service)-[:DEPENDS_ON]->(:Service {name: 'auth-service'})
RETURN t.name AS team, s.name AS service ORDER BY team"""),
    ("Q2 Everything a ledger outage reaches, up to 3 hops",
     """MATCH (s:Service)-[:DEPENDS_ON*1..3]->(:Service {name: 'ledger-service'})
RETURN DISTINCT s.name AS service ORDER BY service"""),
    ("Q3 Which causes repeat?",
     """MATCH (i:Incident)-[:CAUSED_BY]->(c:Cause)
RETURN c.name AS cause, count(i) AS incidents ORDER BY incidents DESC, cause"""),
]


def plan(graph):
    """Turn the networkx graph into batched, parameterized Cypher statements."""
    statements = [(CONSTRAINT.format(key=f"{label.lower()}_name", label=label), {}) for label in ENTITY_TYPES]
    by_label = defaultdict(list)
    for node, data in graph.nodes(data=True):
        by_label[data["type"]].append(node)
    for label in ENTITY_TYPES:
        if by_label[label]:
            statements.append((LOAD_NODES.format(label=label), {"names": sorted(by_label[label])}))
    by_rel = defaultdict(list)
    for a, b, data in graph.edges(data=True):
        by_rel[data["relation"]].append({"a": a, "b": b, "sources": sorted(data["sources"])})
    loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for rel, (s_label, o_label) in RELATIONS.items():
        if by_rel[rel]:
            q = LOAD_RELS.format(s_label=s_label, o_label=o_label, rel=rel)
            statements.append((q, {"rows": by_rel[rel], "loaded_at": loaded_at}))
    return statements


def show_counts(session, title):
    labels = ", ".join(f"{r['label']} {r['n']}" for r in session.run(COUNT_LABELS))
    rels = ", ".join(f"{r['type']} {r['n']}" for r in session.run(COUNT_RELS))
    print(f"{title}\n  nodes: {labels}\n  relationships: {rels}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print", action="store_true", help="print the Cypher, don't connect")
    parser.add_argument("--reset", action="store_true", help="delete all nodes first (demo database only)")
    args = parser.parse_args()

    graph = GraphRAG(load_corpus()).graph
    statements = plan(graph)

    if args.print:
        for q, params in statements:
            sizes = {k: (len(v) if isinstance(v, list) else v) for k, v in params.items()}
            print(q + (f"\n// params: {sizes}" if params else "") + "\n")
        print("// validation\n" + "\n".join([COUNT_LABELS, COUNT_RELS, ORPHANS, UNKNOWN_TYPES]) + "\n")
        for title, q in QUERIES:
            print(f"// {title}\n{q}\n")
        return

    from neo4j import GraphDatabase

    uri = os.environ["NEO4J_URI"]
    auth = (os.getenv("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session() as session:
        if args.reset:
            session.run("MATCH (n) DETACH DELETE n")
        for q, params in statements[: len(ENTITY_TYPES)]:
            session.run(q, params)
        print(f"Constraints: {len(ENTITY_TYPES)} (one per label)")
        for run in (1, 2):
            for q, params in statements[len(ENTITY_TYPES):]:
                session.run(q, params)
            show_counts(session, f"Load {run}:" + ("" if run == 1 else " same counts means MERGE created no duplicates"))
        orphans = session.run(ORPHANS).single()["orphans"]
        unknown = session.run(UNKNOWN_TYPES, allowed=list(RELATIONS)).single()["unknown"]
        print(f"Validation: {orphans} orphans, {unknown} unknown relationship types\n")
        for title, q in QUERIES:
            rows = [dict(r) for r in session.run(q)]
            print(title)
            for row in rows:
                print("  " + ", ".join(f"{k}: {v}" for k, v in row.items()))
        print("\nNext: open Neo4j Browser and run the same queries to see the graph view.")


if __name__ == "__main__":
    main()
