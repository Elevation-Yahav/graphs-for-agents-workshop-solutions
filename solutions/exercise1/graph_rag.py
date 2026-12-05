"""Exercise 1 solution: build a knowledge graph from the corpus and retrieve from it.

Run the comparison with:  python -m exercise1.compare --solution
Inspect the graph with:   python -m solutions.exercise1.graph_rag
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

# ---------------------------------------------------------------- step 1: extract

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

EXTRACT_PROMPT = """Extract a knowledge graph from the document below.

Entity types: {entity_types}
Relations (subject type -> object type):
{relations}

Rules:
- Use only these entity types and relations. Skip facts that don't fit.
- DEPENDS_ON means the subject needs the object to work.
- OCCURRED_IN is the service where an incident happened; AFFECTED is any other service it impacted.
- Services: use the hyphenated id when the text gives one (e.g. "ledger-service").
- Teams: the team name without the word "team" (e.g. "Core Banking").
- Causes: a short generic category of 2-4 words (e.g. "expired certificate"), so the same
  kind of cause in different incidents gets the same name.
- Only extract facts the document states.

Return JSON only:
{{"triples": [{{"subject": "...", "subject_type": "...", "relation": "...", "object": "...", "object_type": "..."}}]}}

Document id: {doc_id}
---
{text}"""


def extract(docs: list[dict], refresh: bool = False) -> list[dict]:
    """Run LLM extraction on every document; cache results so reruns cost nothing."""
    path = cache_path(f"triples-{llm.PROVIDER}.json")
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


RESOLVE_CAUSES_PROMPT = """These cause labels were extracted from separate incident reports, one report at a time,
so the same root cause may have been named in different words. Each label is followed by the
report text it came from.

{causes}

Group the labels that describe the same root cause (the same kind of failure, whatever component it
hit). Give every group one short generic name of 2-4 words, lowercase. Labels with a cause of their
own keep a group of their own.

Return JSON only, mapping every label above to its group name:
{{"groups": {{"<label>": "<group name>"}}}}"""


def _cause_context(doc_text: str) -> str:
    """The report's "Cause:" line if it has one, else its opening."""
    for line in doc_text.splitlines():
        if line.lower().startswith("cause:"):
            return line.strip()
    return " ".join(doc_text.split())[:400]


def resolve_causes(triples: list[dict], docs: list[dict], refresh: bool = False) -> list[dict]:
    """Entity resolution for causes: one LLM call sees every cause label at once and merges synonyms.

    Extraction reads one document at a time, so it can name the same root cause two ways ("expired
    certificate" vs "expired tls certificate"). Rules can't catch every variant; this pass can,
    because it sees all the labels together. The mapping is cached like the extraction.
    """
    labels = sorted({t["object"] for t in triples if t["relation"] == "CAUSED_BY"})
    if len(labels) < 2:
        return triples
    path = cache_path(f"cause-groups-{llm.PROVIDER}.json")
    groups = json.loads(path.read_text()) if path.exists() and not refresh else {}
    if set(groups) != set(labels):
        text = {d["id"]: d["text"] for d in docs}
        sources = {t["object"]: t["source"] for t in triples if t["relation"] == "CAUSED_BY"}
        listing = "\n".join(f'- "{label}": {_cause_context(text[sources[label]])}' for label in labels)
        try:
            reply = llm.chat_json(RESOLVE_CAUSES_PROMPT.format(causes=listing))
            groups = reply.get("groups", {}) if isinstance(reply, dict) else {}
        except ValueError:  # unparseable reply: keep the labels as extracted
            groups = {}
        groups = {label: str(groups.get(label) or label).strip().lower() for label in labels}
        path.write_text(json.dumps(groups, indent=1))
    merged = {k: v for k, v in groups.items() if k.lower() != v}  # skip case-only changes
    if merged:
        print("Merged causes: " + "; ".join(f"{k} -> {v}" for k, v in merged.items()), flush=True)
    return [{**t, "object": groups.get(t["object"], t["object"])} if t["relation"] == "CAUSED_BY" else t
            for t in triples]


# ---------------------------------------------------------------- step 2: load and resolve

SERVICE_ALIASES = {
    "auth": "auth-service",
    "ledger": "ledger-service",
    "payments": "payments-service",
    "payment-service": "payments-service",
    "notifications": "notifications-service",
    "reporting": "reporting-service",
    "gateway": "api-gateway",
    "portal": "customer-portal",
    "fraud-detection-service": "fraud-detection",
}


def normalize(name: str, etype: str) -> str:
    """Map surface forms of one entity to one canonical node id."""
    key = re.sub(r"\s+", " ", name.strip())
    key = re.sub(r"^(the|a|an) ", "", key, flags=re.I)
    if etype == "Service":
        key = key.lower().replace("_", "-").replace(" ", "-")
        key = re.sub(r"-svc$", "-service", key)
        return SERVICE_ALIASES.get(key, key)
    if etype == "Team":
        key = re.sub(r" team$", "", key, flags=re.I)
        return " ".join(w.capitalize() for w in key.split())
    if etype == "Incident":
        return key.upper()
    if etype == "Cause":
        return key.lower()
    return key  # Person: keep as written


def build_graph(triples: list[dict]) -> tuple[nx.MultiDiGraph, dict]:
    graph = nx.MultiDiGraph()
    raw_names = set()
    for t in triples:
        s_type, o_type = RELATIONS[t["relation"]]  # trust the schema over the model's type labels
        raw_names.update([(t["subject"], s_type), (t["object"], o_type)])
        s, o = normalize(t["subject"], s_type), normalize(t["object"], o_type)
        graph.add_node(s, type=s_type)
        graph.add_node(o, type=o_type)
        if graph.has_edge(s, o, key=t["relation"]):
            graph.edges[s, o, t["relation"]]["sources"].add(t["source"])
        else:
            graph.add_edge(s, o, key=t["relation"], relation=t["relation"], sources={t["source"]})
    stats = {"triples": len(triples), "names_before_merge": len(raw_names), "nodes_after_merge": graph.number_of_nodes()}
    return graph, stats


# ---------------------------------------------------------------- step 3: retrieve


def _variants(node: str) -> set[str]:
    base = node.lower()
    out = {base, base.replace("-", " ")}
    for suffix in ("-service", " service"):
        if base.endswith(suffix):
            out.add(base[: -len(suffix)])
    return {v for v in out if len(v) > 2}


def find_seeds(graph: nx.MultiDiGraph, question: str) -> list[str]:
    q = question.lower()
    return [n for n in graph.nodes if any(re.search(rf"\b{re.escape(v)}\b", q) for v in _variants(n))]


def neighborhood(graph: nx.MultiDiGraph, seeds: list[str], hops: int, max_edges_per_node: int) -> list[tuple]:
    """BFS in both directions from the seeds; cap edges per node so hubs don't flood the context."""
    seen, edges = set(seeds), []
    frontier = deque((s, 0) for s in seeds)
    while frontier:
        node, depth = frontier.popleft()
        if depth == hops:
            continue
        incident = list(graph.out_edges(node, keys=True, data=True)) + list(graph.in_edges(node, keys=True, data=True))
        for u, v, _, data in incident[:max_edges_per_node]:
            edge = (u, data["relation"], v, tuple(sorted(data["sources"])))
            if edge not in edges:
                edges.append(edge)
            other = v if u == node else u
            if other not in seen:
                seen.add(other)
                frontier.append((other, depth + 1))
    return edges


class GraphRAG:
    def __init__(self, docs: list[dict], hops: int = 2, max_edges_per_node: int = 15, max_source_docs: int = 4,
                 refresh: bool = False):
        self.docs = {d["id"]: d["text"] for d in docs}
        self.graph, self.stats = build_graph(resolve_causes(extract(docs, refresh), docs, refresh))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the graph and print it.")
    parser.add_argument("--refresh", action="store_true", help="re-run extraction instead of using the cache")
    args = parser.parse_args()
    rag = GraphRAG(load_corpus(), refresh=args.refresh)
    print(rag.stats)
    for u, v, d in sorted(rag.graph.edges(data=True), key=lambda e: (e[2]["relation"], e[0])):
        print(f"{u} -[{d['relation']}]-> {v}")
