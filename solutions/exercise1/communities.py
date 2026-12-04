"""Exercise 1 stretch solution: answer global questions from community summaries.

A small version of Microsoft GraphRAG's global search:
  1. split the graph into communities (Louvain here; Microsoft uses hierarchical Leiden),
  2. summarize each community once, ahead of time,
  3. at query time, ask every summary for a partial answer (map), then combine them (reduce).

  python -m solutions.exercise1.communities
  python -m solutions.exercise1.communities --question "Which teams have had the most incidents?"
"""
from __future__ import annotations

import argparse
import json

import networkx as nx

from common import llm
from common.data import cache_path, load_corpus, load_questions
from solutions.exercise1.graph_rag import GraphRAG

SUMMARY_PROMPT = """Below are facts from one cluster of a company knowledge graph.
Write one paragraph that says what this cluster is about. Name the entities, and point out
any pattern that repeats (for example the same cause behind several incidents).

Facts:
{facts}"""

MAP_PROMPT = """Community summary:
{summary}

Question: {question}

Give the part of the answer this summary supports, in 1-3 sentences, with entity names.
If the summary has nothing relevant, reply exactly: NONE"""

REDUCE_PROMPT = """Partial answers from different parts of a knowledge graph:
{partials}

Question: {question}

Combine them into one answer. Merge duplicates, and count how often each item appears
across the partial answers when that matters for the question."""


def detect_communities(graph: nx.MultiDiGraph, seed: int = 42) -> list[set[str]]:
    simple = nx.Graph(graph.to_undirected())  # Louvain wants an undirected simple graph
    return [c for c in nx.community.louvain_communities(simple, seed=seed) if len(c) > 1]


def summarize_communities(graph: nx.MultiDiGraph, refresh: bool = False) -> list[str]:
    path = cache_path(f"community-summaries-{llm.PROVIDER}.json")
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    summaries = []
    for i, members in enumerate(detect_communities(graph)):
        facts = "\n".join(f"{u} -[{d['relation']}]-> {v}" for u, v, d in graph.subgraph(members).edges(data=True))
        summaries.append(llm.chat(SUMMARY_PROMPT.format(facts=facts), max_tokens=300))
        print(f"  community {i}: {len(members)} nodes")
    path.write_text(json.dumps(summaries, indent=1))
    return summaries


def global_answer(question: str, summaries: list[str]) -> str:
    partials = []
    for summary in summaries:
        reply = llm.chat(MAP_PROMPT.format(summary=summary, question=question), max_tokens=200).strip()
        if reply.upper() != "NONE":
            partials.append(reply)
    if not partials:
        return "No community summary was relevant to the question."
    return llm.chat(REDUCE_PROMPT.format(partials="\n- ".join([""] + partials), question=question), max_tokens=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default=next(q["question"] for q in load_questions() if q["type"] == "global"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    rag = GraphRAG(load_corpus())
    summaries = summarize_communities(rag.graph, refresh=args.refresh)
    print(f"\n{len(summaries)} community summaries\n")
    print(f"Q: {args.question}\n")
    print(global_answer(args.question, summaries))
    print(f"\nLLM usage this run: {llm.USAGE}")
