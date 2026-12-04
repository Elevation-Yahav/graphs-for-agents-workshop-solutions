"""Exercise 2 stretch solution: write what the agent did back into the Exercise 1 graph.

Semantic memory (facts: who owns what) and episodic memory (events: what the agent did, when)
in one graph, as AriGraph does. Afterwards you can ask: what has the agent done about ledger-service?

  python -m solutions.exercise2.memory --request 3
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

from common.data import load_corpus
from solutions.exercise1.graph_rag import GraphRAG
from solutions.exercise2.planner import execute, plan_with_retries


def write_back(graph: nx.MultiDiGraph, request: str, steps: list[dict], results: dict) -> str:
    """Add one Run node and one Event node per step, linked to every known entity the step touched."""
    run_id = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    graph.add_node(run_id, type="Run", request=request)
    for step in steps:
        event = f"{run_id}/{step['id']}"
        graph.add_node(event, type="Event", tool=step["tool"])
        graph.add_edge(run_id, event, key="HAS_STEP", relation="HAS_STEP", sources={run_id})
        touched_text = json.dumps(step.get("args", {})) + json.dumps(results.get(step["id"]), default=str)
        for node, data in list(graph.nodes(data=True)):
            if data.get("type") in {"Service", "Team", "Person"} and node in touched_text:
                graph.add_edge(event, node, key="TOUCHED", relation="TOUCHED", sources={run_id})
    return run_id


def history_of(graph: nx.MultiDiGraph, entity: str) -> list[str]:
    return [f"{u} ({graph.nodes[u]['tool']})" for u, _, d in graph.in_edges(entity, data=True) if d["relation"] == "TOUCHED"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=int, default=3)
    parser.add_argument("--entity", default="ledger-service")
    args = parser.parse_args()
    request = Path(__file__).resolve().parents[2].joinpath("exercise2", "requests.txt").read_text().splitlines()[args.request - 1]

    rag = GraphRAG(load_corpus())
    steps = plan_with_retries(request)
    results = execute(steps)
    run_id = write_back(rag.graph, request, steps, results)
    print(f"\nWrote {run_id} into the graph ({rag.graph.number_of_nodes()} nodes now).")
    print(f"Agent events that touched {args.entity}:")
    for line in history_of(rag.graph, args.entity):
        print(f"  {line}")
