"""Exercise 1: build a knowledge graph from the corpus and retrieve from it.

Work through the four TODOs in order. Check each step as you go:
  python -m exercise1.graph_rag            # steps 1-2: builds the graph and prints it
  python -m exercise1.compare              # step 3-4: runs all questions through both retrievers
  python -m exercise1.compare --question q3

Extraction results are cached in .cache/, so you pay for extraction once.
Use --refresh after changing the prompt.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, deque

import networkx as nx
import numpy as np

from common import llm
from common.data import cache_path, load_corpus

# ---------------------------------------------------------------- step 1: extract (10 min)

ENTITY_TYPES = ["Person", "Team", "Service", "Incident", "Cause"]

# relation -> (subject type, object type)
RELATIONS = {
    "OWNS": ("Team", "Service"),
    "LEADS": ("Person", "Team"),
    "MEMBER_OF": ("Person", "Team"),
    "DEPENDS_ON": ("Service", "Service"),
    "OCCURRED_IN": ("Incident", "Service"),
    "AFFECTED": ("Incident", "Service"),
    "CAUSED_BY": ("Incident", "Cause"),
}

# TODO step 1: write a schema-guided extraction prompt.
# It receives {entity_types}, {relations}, {doc_id} and {text} via str.format
# (so write literal braces in your JSON example as {{ and }}).
# It must ask for JSON shaped like:
#   {"triples": [{"subject": "...", "subject_type": "...", "relation": "...", "object": "...", "object_type": "..."}]}
# Think about:
#   - What does DEPENDS_ON mean, which direction does it go?
#   - How should the model name services and teams so names line up across documents?
#   - How should it name causes so the same cause in two incidents becomes ONE node?
#     (You need that for the global question.)
EXTRACT_PROMPT = """TODO

Document id: {doc_id}
---
{text}"""


def extract(docs: list[dict], refresh: bool = False) -> list[dict]:
    """Run LLM extraction on every document; cache results so reruns cost nothing. Provided."""
    if EXTRACT_PROMPT.startswith("TODO"):
        raise NotImplementedError("TODO step 1: write EXTRACT_PROMPT")
    path = cache_path(f"triples-{llm.PROVIDER}-starter.json")
    if path.exists() and not refresh:
        return json.loads(path.read_text())

    # Progress is saved after every document, so an interrupted run picks up where it stopped.
    partial_path = path.with_suffix(".partial.json")
    done = json.loads(partial_path.read_text()) if partial_path.exists() and not refresh else {}
    todo = [d for d in docs if d["id"] not in done]
    if todo:
        print(f"Extracting triples from {len(todo)} documents with {llm.MODEL or llm.PROVIDER} (one call each, cached for next time)...",
              flush=True)

    relations = "\n".join(f"- {r}: {s} -> {o}" for r, (s, o) in RELATIONS.items())
    for i, doc in enumerate(todo, 1):
        prompt = EXTRACT_PROMPT.format(
            entity_types=", ".join(ENTITY_TYPES), relations=relations, doc_id=doc["id"], text=doc["text"]
        )
        result = llm.chat_json(prompt)
        done[doc["id"]] = [{**t, "source": doc["id"]} for t in result.get("triples", [])
                           if t.get("relation") in RELATIONS]  # enforce the schema: drop invented relations
        partial_path.write_text(json.dumps(done, indent=1))
        print(f"  [{i}/{len(todo)}] extracted {doc['id']}", flush=True)

    triples = [t for d in docs for t in done.get(d["id"], [])]
    path.write_text(json.dumps(triples, indent=1))
    partial_path.unlink(missing_ok=True)
    return triples


# ---------------------------------------------------------------- step 2: load and resolve (10 min)


def normalize(name: str, etype: str) -> str:
    """Map surface forms of one entity to one canonical node id.

    TODO step 2a. The corpus says "auth-service", "the auth service", "Auth svc" and "the Auth
    service" for the same thing, and "the ledger" for ledger-service. Make them one node.
    Hints: strip leading "the"; for services lowercase and hyphenate, map "-svc" to "-service",
    then apply a small alias table; for teams drop a trailing " team".
    """
    return name.strip()


def build_graph(triples: list[dict]) -> tuple[nx.MultiDiGraph, dict]:
    """TODO step 2b. Build a MultiDiGraph from the triples.

    - Node id = normalize(name, type); store the type as a node attribute.
      Tip: take types from RELATIONS[relation], not from the model's labels.
    - One edge per (subject, object, relation): use key=relation, store relation=... and
      sources={doc ids}; if the edge already exists, add the new source to its set.
    - Return (graph, stats) where stats counts distinct (name, type) pairs before
      normalizing and nodes after, so you can see what merging did.
    """
    raise NotImplementedError("TODO step 2b: build_graph")


# ---------------------------------------------------------------- step 3: retrieve (15 min)


def find_seeds(graph: nx.MultiDiGraph, question: str) -> list[str]:
    """TODO step 3a. Return the nodes the question mentions.

    A plain substring check misses "the auth service" -> node "auth-service". Try matching a few
    variants of each node name (with spaces instead of hyphens, without the "-service" suffix),
    on word boundaries so "data" doesn't match "database".
    """
    raise NotImplementedError("TODO step 3a: find_seeds")


def neighborhood(graph: nx.MultiDiGraph, seeds: list[str], hops: int, max_edges_per_node: int) -> list[tuple]:
    """TODO step 3b. Collect edges within `hops` of the seeds, following edges in BOTH directions.

    Return a list of (subject, relation, object, sources) tuples without duplicates.
    Useful: graph.out_edges(n, keys=True, data=True) and graph.in_edges(n, keys=True, data=True).
    Cap the edges you take per node at max_edges_per_node so a hub can't flood the context.
    """
    raise NotImplementedError("TODO step 3b: neighborhood")


class GraphRAG:
    """Provided: wires your functions together. Read retrieve() to see what the LLM gets."""

    def __init__(self, docs: list[dict], hops: int = 2, max_edges_per_node: int = 15, max_source_docs: int = 4,
                 refresh: bool = False):
        self.docs = {d["id"]: d["text"] for d in docs}
        self.graph, self.stats = build_graph(extract(docs, refresh))
        self.hops, self.max_edges, self.max_source_docs = hops, max_edges_per_node, max_source_docs
        # Fallback for questions that name no entity: embed a short description of each node.
        self.node_ids = list(self.graph.nodes)
        descriptions = [self._describe(n) for n in self.node_ids]
        self.embedder = llm.Embedder().fit(list(self.docs.values()) + descriptions)
        self.node_vecs = self.embedder.embed(descriptions)

    def _describe(self, node: str) -> str:
        facts = [f"{u} {d['relation']} {v}" for u, v, d in self.graph.edges(node, data=True)]
        return f"{self.graph.nodes[node]['type']} {node}: " + "; ".join(facts)

    def retrieve(self, question: str) -> str:
        seeds = find_seeds(self.graph, question)
        if not seeds:
            scores = self.node_vecs @ self.embedder.embed([question])[0]
            seeds = [self.node_ids[i] for i in np.argsort(scores)[::-1][:3]]
        edges = neighborhood(self.graph, seeds, self.hops, self.max_edges)
        facts = "\n".join(f"{u} -[{rel}]-> {v}  (sources: {', '.join(src)})" for u, rel, v, src in edges)
        counts = Counter(s for *_, src in edges for s in src)
        docs = "\n\n".join(f"[{d}]\n{self.docs[d]}" for d, _ in counts.most_common(self.max_source_docs))
        return f"Seed entities: {', '.join(seeds)}\n\nGraph facts:\n{facts}\n\nSource documents:\n{docs}"


# Step 4 (compare) happens in exercise1/compare.py.

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the graph and print it.")
    parser.add_argument("--refresh", action="store_true", help="re-run extraction instead of using the cache")
    args = parser.parse_args()
    triples = extract(load_corpus(), refresh=args.refresh)
    print(f"{len(triples)} triples extracted")
    graph, stats = build_graph(triples)
    print(stats)
    for u, v, d in sorted(graph.edges(data=True), key=lambda e: (e[2]["relation"], e[0])):
        print(f"{u} -[{d['relation']}]-> {v}")
