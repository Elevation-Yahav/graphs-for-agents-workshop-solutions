"""Exercise 2 Part A solution: plan as a DAG, validate it, execute it by topological generations.

  python -m solutions.exercise2.planner              # first request in exercise2/requests.txt
  python -m solutions.exercise2.planner --request 2
  python -m solutions.exercise2.planner --text "Who owns the ledger and what was its last incident?"
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx

from common import llm
from exercise2.tools import TOOLS, describe_tools

PLAN_PROMPT = """Turn the request into a plan of tool calls.

Tools:
{tools}

Return JSON only:
{{"steps": [{{"id": "s1", "tool": "<tool name>", "args": {{"<arg>": <value>}}, "depends_on": []}}]}}

Rules:
- Each step calls exactly one tool, with keyword arguments that match its signature.
- To pass an earlier step's output as an argument, use the string "$<step id>" (e.g. "$s1"),
  and list that step in depends_on.
- Steps that don't need each other's output must not depend on each other: they run in parallel.
- Use as few steps as the request needs.

Request: {request}"""

REPAIR_PROMPT = """{plan_prompt}

Your previous plan:
{plan}

It failed validation:
{errors}

Return a corrected plan, JSON only."""


# ---------------------------------------------------------------- plan


def plan(request: str, previous: list[dict] | None = None, errors: list[str] | None = None) -> list[dict]:
    prompt = PLAN_PROMPT.format(tools=describe_tools(), request=request)
    if previous is not None:
        prompt = REPAIR_PROMPT.format(plan_prompt=prompt, plan=json.dumps(previous, indent=1), errors="\n".join(errors))
    result = llm.chat_json(prompt)
    return result["steps"] if isinstance(result, dict) else result


# ---------------------------------------------------------------- validate


def refs_in(value) -> set[str]:
    """All "$s1"-style references anywhere inside an argument value."""
    if isinstance(value, str) and value.startswith("$"):
        return {value[1:]}
    if isinstance(value, list):
        return set().union(*(refs_in(v) for v in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(refs_in(v) for v in value.values())) if value else set()
    return set()


def to_graph(steps: list[dict]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for step in steps:
        graph.add_node(step["id"], step=step)
    for step in steps:
        for dep in step.get("depends_on", []):
            graph.add_edge(dep, step["id"])
    return graph


def validate(steps: list[dict]) -> list[str]:
    errors = []
    ids = [s.get("id") for s in steps]
    if len(ids) != len(set(ids)):
        errors.append(f"Duplicate step ids: {ids}")
    for step in steps:
        sid, tool, args = step.get("id"), step.get("tool"), step.get("args", {})
        deps = set(step.get("depends_on", []))
        if tool not in TOOLS:
            errors.append(f"{sid}: unknown tool {tool!r}")
            continue
        try:
            inspect.signature(TOOLS[tool]).bind(**args)
        except TypeError as err:
            errors.append(f"{sid}: bad arguments for {tool}: {err}")
        for missing in deps - set(ids):
            errors.append(f"{sid}: depends on missing step {missing!r}")
        for ref in refs_in(args) - deps:
            errors.append(f"{sid}: uses ${ref} but does not list {ref!r} in depends_on")
    graph = to_graph(steps)
    if not nx.is_directed_acyclic_graph(graph):
        errors.append(f"Plan has a cycle: {nx.find_cycle(graph)}")
    return errors


def plan_with_retries(request: str, max_retries: int = 2) -> list[dict]:
    steps = plan(request)
    for attempt in range(max_retries + 1):
        errors = validate(steps)
        if not errors:
            return steps
        print(f"Plan rejected (attempt {attempt + 1}):\n  " + "\n  ".join(errors))
        if attempt < max_retries:
            steps = plan(request, previous=steps, errors=errors)
    raise RuntimeError("No valid plan after retries.")


# ---------------------------------------------------------------- execute


def resolve(value, results: dict):
    """Replace "$s1" references with step outputs, recursively."""
    if isinstance(value, str) and value.startswith("$") and value[1:] in results:
        return results[value[1:]]
    if isinstance(value, list):
        return [resolve(v, results) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, results) for k, v in value.items()}
    return value


def run_step(step: dict, results: dict):
    args = resolve(step.get("args", {}), results)
    return TOOLS[step["tool"]](**args)


def execute(steps: list[dict]) -> dict:
    graph = to_graph(steps)
    results: dict = {}
    with ThreadPoolExecutor() as pool:
        for n, generation in enumerate(nx.topological_generations(graph), start=1):
            start = time.perf_counter()
            batch = [graph.nodes[sid]["step"] for sid in generation]
            outputs = pool.map(lambda s: run_step(s, results), batch)
            for step, output in zip(batch, outputs):
                results[step["id"]] = output
            names = ", ".join(f"{s['id']}:{s['tool']}" for s in batch)
            print(f"generation {n} ({time.perf_counter() - start:.2f}s, {'parallel' if len(batch) > 1 else 'single'}): {names}")
    return results


def show(steps: list[dict], results: dict) -> None:
    graph = to_graph(steps)
    for sink in (n for n in graph if graph.out_degree(n) == 0):
        output = results[sink]
        print(f"\n=== output of {sink} ===")
        if isinstance(output, dict) and all(isinstance(v, str) for v in output.values()):
            for key, text in output.items():
                print(f"\n[{key}]\n{text}")
        else:
            print(output if isinstance(output, str) else json.dumps(output, indent=1))


def main(plan_fn=plan_with_retries) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=int, default=1, help="line number in exercise2/requests.txt")
    parser.add_argument("--text", help="a request of your own")
    args = parser.parse_args()
    requests = Path(__file__).resolve().parents[2].joinpath("exercise2", "requests.txt").read_text().splitlines()
    request = args.text or requests[args.request - 1]

    print(f"Request: {request}\n")
    steps = plan_fn(request)
    print("Plan:\n" + json.dumps(steps, indent=1) + "\n")
    results = execute(steps)
    show(steps, results)
    print(f"\nLLM usage this run: {llm.USAGE}")


if __name__ == "__main__":
    main()
