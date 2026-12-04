"""Block 1 live demo (5 min): text -> triples -> graph, and the duplicate-entity problem.

  python -m demos.block1_extraction_demo            # prints triples and the graph
  python -m demos.block1_extraction_demo --draw     # also saves demo_graph.png (needs matplotlib)

The three paragraphs name the same service three ways on purpose. Run it once, show the duplicate
nodes, then point at normalize() in the Exercise 1 solution and rerun with --resolve.
"""
from __future__ import annotations

import argparse

import networkx as nx

from common import llm
from solutions.exercise1.graph_rag import ENTITY_TYPES, EXTRACT_PROMPT, RELATIONS, normalize

PARAGRAPHS = [
    "The Identity team, led by Maya Cohen, owns auth-service.",
    "The API gateway depends on the Auth service to validate every token.",
    "INC-101 happened in the auth svc: an expired TLS certificate broke token validation.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolve", action="store_true", help="merge duplicate entities with normalize()")
    parser.add_argument("--draw", action="store_true")
    args = parser.parse_args()

    relations = "\n".join(f"- {r}: {s} -> {o}" for r, (s, o) in RELATIONS.items())
    graph = nx.MultiDiGraph()
    for i, text in enumerate(PARAGRAPHS, start=1):
        prompt = EXTRACT_PROMPT.format(entity_types=", ".join(ENTITY_TYPES), relations=relations, doc_id=f"p{i}", text=text)
        for t in llm.chat_json(prompt).get("triples", []):
            if t.get("relation") not in RELATIONS:
                continue
            s_type, o_type = RELATIONS[t["relation"]]
            s, o = t["subject"], t["object"]
            if args.resolve:
                s, o = normalize(s, s_type), normalize(o, o_type)
            graph.add_edge(s, o, key=t["relation"], relation=t["relation"])
            print(f"p{i}: {s} -[{t['relation']}]-> {o}")

    print(f"\n{graph.number_of_nodes()} nodes: {sorted(graph.nodes)}")
    if args.draw:
        import matplotlib.pyplot as plt

        pos = nx.spring_layout(graph, seed=7)
        nx.draw_networkx(graph, pos, node_color="#dbe8f5", node_size=1800, font_size=8)
        nx.draw_networkx_edge_labels(graph, pos, edge_labels={(u, v): d["relation"] for u, v, d in graph.edges(data=True)}, font_size=7)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("demo_graph.png", dpi=150)
        print("Saved demo_graph.png")


if __name__ == "__main__":
    main()
