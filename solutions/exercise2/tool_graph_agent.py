"""Exercise 2 Part B solution: a step-by-step agent whose next-tool choices come from a tool graph.

The ToolNet idea from the paper: instead of showing the model every tool at every step, show
only the tools that may follow the last one. Fewer tools in the prompt, fewer invalid moves.

  python -m solutions.exercise2.tool_graph_agent               # restricted by the tool graph
  python -m solutions.exercise2.tool_graph_agent --all-tools   # baseline: every tool, every step
  python -m solutions.exercise2.tool_graph_agent --request 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx

from common import llm
from exercise2.tools import TOOLS, describe_tools
from solutions.exercise2.planner import resolve

START, FINISH = "START", "FINISH"

TOOL_GRAPH = nx.DiGraph([
    (START, "find_service"), (START, "search_incidents"), (START, "get_owner"),
    ("find_service", "get_dependents"), ("find_service", "get_owner"), ("find_service", "search_incidents"),
    ("get_dependents", "get_dependents"), ("get_dependents", "get_owner"), ("get_dependents", "search_incidents"),
    ("get_owner", "search_incidents"), ("get_owner", "draft_message"), ("get_owner", "summarize"),
    ("search_incidents", "get_owner"), ("search_incidents", "draft_message"), ("search_incidents", "summarize"),
    ("summarize", "draft_message"), ("summarize", FINISH),
    ("draft_message", FINISH),
    ("get_owner", FINISH), ("search_incidents", FINISH),
])

STEP_PROMPT = """You are completing a request one tool call at a time.

Request: {request}

Steps so far (refer to an earlier output with "$<step id>", e.g. "$s1"):
{history}

You may call ONLY one of these tools next:
{tools}
{finish}
Return JSON only: {{"tool": "<name>", "args": {{...}}}}"""

FINISH_LINE = 'Or, if the request is done, return {"tool": "FINISH", "args": {}}.\n'


def candidates(last_tool: str, all_tools: bool) -> list[str]:
    if all_tools:
        return list(TOOLS) + [FINISH]
    return list(TOOL_GRAPH.successors(last_tool))


def short(value, limit: int = 400) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= limit else text[:limit] + "..."


def run(request: str, all_tools: bool = False, max_steps: int = 8) -> dict:
    results, history, last = {}, [], START
    prompt_tokens, invalid = [], 0
    for n in range(1, max_steps + 1):
        allowed = candidates(last, all_tools)
        tools = describe_tools([t for t in allowed if t != FINISH])
        prompt = STEP_PROMPT.format(
            request=request, history="\n".join(history) or "(none)", tools=tools,
            finish=FINISH_LINE if FINISH in allowed else "",
        )
        prompt_tokens.append(llm.approx_tokens(prompt))
        choice = llm.chat_json(prompt)
        tool = choice.get("tool")
        if tool not in allowed:
            invalid += 1
            history.append(f"(rejected: {tool!r} is not allowed after {last})")
            continue
        if tool == FINISH:
            break
        sid = f"s{n}"
        try:
            results[sid] = TOOLS[tool](**resolve(choice.get("args", {}), results))
        except Exception as err:  # noqa: BLE001 - show the model its mistake and continue
            invalid += 1
            history.append(f"(error calling {tool}: {err})")
            continue
        history.append(f"{sid}: {tool}({json.dumps(choice.get('args', {}))}) -> {short(results[sid])}")
        print(history[-1])
        last = tool
    avg = sum(prompt_tokens) / len(prompt_tokens)
    return {"steps": len(results), "invalid_choices": invalid, "avg_prompt_tokens": round(avg),
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=int, default=1)
    parser.add_argument("--all-tools", action="store_true", help="baseline: show every tool at every step")
    args = parser.parse_args()
    request = Path(__file__).resolve().parents[2].joinpath("exercise2", "requests.txt").read_text().splitlines()[args.request - 1]
    print(f"Request: {request}\nMode: {'all tools' if args.all_tools else 'tool graph'}\n")
    outcome = run(request, all_tools=args.all_tools)
    print(f"\nsteps={outcome['steps']}  invalid_choices={outcome['invalid_choices']}  "
          f"avg_prompt_tokens={outcome['avg_prompt_tokens']}")
    print(f"LLM usage this run: {llm.USAGE}")
