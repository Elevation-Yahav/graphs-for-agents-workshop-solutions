"""Exercise 2 Part A: an agent that plans as a DAG, validates the plan, then executes it.

Three TODOs: the planning prompt, validate(), execute(). Everything else is provided.

  python -m exercise2.planner                 # first request in exercise2/requests.txt
  python -m exercise2.planner --request 2
  python -m exercise2.planner --text "Who owns the ledger and what was its last incident?"

The tools live in exercise2/tools.py. Read their docstrings first.
"""
from __future__ import annotations

import argparse
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx

from common import llm
from exercise2.tools import TOOLS, describe_tools

# ---------------------------------------------------------------- step 1: plan

# TODO step 1: write the planning prompt. It receives {tools} and {request} via str.format
# (write literal JSON braces as {{ and }}). The model must return JSON like:
#   {"steps": [{"id": "s1", "tool": "find_service", "args": {"name": "auth"}, "depends_on": []},
#              {"id": "s2", "tool": "get_dependents", "args": {"service": "$s1"}, "depends_on": ["s1"]}]}
# Convention: "$s1" in an argument means "the output of step s1".
# Tell the model when steps should NOT depend on each other, so independent steps can run in parallel.
PLAN_PROMPT = """TODO

Tools:
{tools}

Request: {request}"""

REPAIR_PROMPT = """{plan_prompt}

Your previous plan:
{plan}

It failed validation:
{errors}

Return a corrected plan, JSON only."""


def plan(request: str, previous: list[dict] | None = None, errors: list[str] | None = None) -> list[dict]:
    """Provided. Asks for a plan, or a repaired plan when given the previous plan and its errors."""
    if PLAN_PROMPT.startswith("TODO"):
        raise NotImplementedError("TODO step 1: write PLAN_PROMPT")
    prompt = PLAN_PROMPT.format(tools=describe_tools(), request=request)
    if previous is not None:
        prompt = REPAIR_PROMPT.format(plan_prompt=prompt, plan=json.dumps(previous, indent=1), errors="\n".join(errors))
    result = llm.chat_json(prompt)
    return result["steps"] if isinstance(result, dict) else result


# ---------------------------------------------------------------- step 2: validate


def refs_in(value) -> set[str]:
    """Provided. All "$s1"-style references anywhere inside an argument value."""
    if isinstance(value, str) and value.startswith("$"):
        return {value[1:]}
    if isinstance(value, list):
        return set().union(*(refs_in(v) for v in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(refs_in(v) for v in value.values())) if value else set()
    return set()


def to_graph(steps: list[dict]) -> nx.DiGraph:
    """Provided. One node per step (the step dict is stored as attribute "step"), edge dep -> step."""
    graph = nx.DiGraph()
    for step in steps:
        graph.add_node(step["id"], step=step)
    for step in steps:
        for dep in step.get("depends_on", []):
            graph.add_edge(dep, step["id"])
    return graph


def validate(steps: list[dict]) -> list[str]:
    """TODO step 2. Return a list of human-readable errors (empty list = valid plan).

    Catch at least:
      - unknown tools (not in TOOLS)
      - depends_on pointing at a step that doesn't exist
      - a "$sN" reference in args whose step is not in depends_on (use refs_in)
      - cycles (nx.is_directed_acyclic_graph / nx.find_cycle on to_graph(steps))
    Bonus: arguments that don't match the tool's signature
      (inspect.signature(TOOLS[tool]).bind(**args) raises TypeError).
    The error text goes back to the LLM, so make it specific.
    """
    raise NotImplementedError("TODO step 2: validate")


def plan_with_retries(request: str, max_retries: int = 2) -> list[dict]:
    """Provided. Plan, validate, and send errors back for repair."""
    steps = plan(request)
    for attempt in range(max_retries + 1):
        errors = validate(steps)
        if not errors:
            return steps
        print(f"Plan rejected (attempt {attempt + 1}):\n  " + "\n  ".join(errors))
        if attempt < max_retries:
            steps = plan(request, previous=steps, errors=errors)
    raise RuntimeError("No valid plan after retries.")


# ---------------------------------------------------------------- step 3: execute


def resolve(value, results: dict):
    """Provided. Replace "$s1" references with step outputs, recursively."""
    if isinstance(value, str) and value.startswith("$") and value[1:] in results:
        return results[value[1:]]
    if isinstance(value, list):
        return [resolve(v, results) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, results) for k, v in value.items()}
    return value


def execute(steps: list[dict]) -> dict:
    """TODO step 3. Run the plan and return {step id: output}.

    - Iterate nx.topological_generations(to_graph(steps)). Steps in one generation don't depend on
      each other: run them in parallel (ThreadPoolExecutor is imported for you).
    - For each step: TOOLS[step["tool"]](**resolve(step["args"], results)).
    - Print each generation and which steps ran together (step 4: log).
    """
    raise NotImplementedError("TODO step 3: execute")


# ---------------------------------------------------------------- provided runner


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=int, default=1, help="line number in exercise2/requests.txt")
    parser.add_argument("--text", help="a request of your own")
    args = parser.parse_args()
    requests = Path(__file__).resolve().parent.joinpath("requests.txt").read_text().splitlines()
    request = args.text or requests[args.request - 1]

    print(f"Request: {request}\n")
    steps = plan_with_retries(request)
    print("Plan:\n" + json.dumps(steps, indent=1) + "\n")
    results = execute(steps)
    show(steps, results)
    print(f"\nLLM usage this run: {llm.USAGE}")


if __name__ == "__main__":
    main()
