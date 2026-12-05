# Graphs for AI Agents: workshop repo

Hands-on code for the lecture on knowledge graphs, GraphRAG and graphs for AI agents,
based on *Graphs Meet AI Agents: Taxonomy, Progress, and Future Opportunities*
([arXiv 2506.18019](https://arxiv.org/abs/2506.18019)).

- **Exercise 1:** build a knowledge graph from a small company corpus, add a graph-enhanced
  retriever, and compare it with vector RAG on local, multi-hop and global questions.
- **Exercise 2:** build an agent that plans as a DAG, validates the plan, and runs it in
  dependency order; then limit its tool choices with a tool graph.

Everything runs locally with Python and `networkx`. No graph database needed.

## Before class: setup

Do this before the lecture, so class time goes to building.

1. Get a free Gemini API key: sign in to [Google AI Studio](https://aistudio.google.com) and create an API key.
2. Run:

```bash
git clone https://github.com/Elevation-Yahav/graphs-for-agents-workshop.git
cd graphs-for-agents-workshop
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY=...       # Windows (cmd): set GEMINI_API_KEY=...
python check_setup.py
```

`check_setup.py` should end with "All set." Run every command from the repo root, as a module
(`python -m exercise1.compare`).

The free tier has low per-minute limits. When you hit one, the code prints
"rate limited, waiting..." and retries by itself: let it run. The free tier may use your prompts
to improve Google's products, which is fine here: the workshop data is fictional.

Optional reading: the paper's Introduction and Section V (memory).

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Free key from Google AI Studio. Anthropic (`ANTHROPIC_API_KEY`) and OpenAI (`OPENAI_API_KEY`) keys work too. One is enough. |
| `LLM_MODEL` | Overrides the default model: `gemma-4-31b-it` on a Gemini key (try `gemini-3.8-flash` if you prefer Gemini), `claude-haiku-5-5` or `gpt-4.1-mini` for the others. |
| `LLM_PROVIDER` | Forces `gemini`, `anthropic` or `openai` when several keys are set. |
| `EMBEDDINGS` | `tfidf` (default, local, no key), `gemini` or `openai`. |

## Layout

```
data/corpus/          18 short documents about "Fernway", a fictional bank (teams, services, incidents)
data/questions.yaml   5 questions for Exercise 1, with expected answers
data/company.json     structured ground truth; Exercise 2's tools read it (Exercise 1 must not)
common/               LLM, embedding and data helpers
exercise1/            vector_rag.py (complete), graph_rag.py (TODOs), compare.py
exercise2/            tools.py (complete), planner.py (TODOs), tool_graph_agent.py (TODOs)
```

## Opening experiment

```bash
python -m exercise1.compare --vector-only --question q3
```

Look at which documents the retriever picked, and at the answer. Is anything missing?

## Exercise 1: Graph memory vs. vector memory

Facts in the corpus are deliberately split across documents, and services go by several names
("auth-service", "the Auth service", "auth svc").

1. **Extract (10 min).** Write `EXTRACT_PROMPT` in `exercise1/graph_rag.py`. Run
   `python -m exercise1.graph_rag` to see your triples. Add `--refresh` after changing the prompt
   (results are cached in `.cache/`).
2. **Load and resolve (10 min).** Implement `normalize()` and `build_graph()`. Compare the
   before/after counts in the printed stats.
3. **Retrieve (15 min).** Implement `find_seeds()` and `neighborhood()`.
4. **Compare (7 min).** `python -m exercise1.compare` runs all five questions through both
   retrievers. Mark which answers are correct and fill in the table it prints.
   Useful flags: `--question q3`, `--show-context`, `--hops 3`.

**Stretch goals**

- Answer the global question (q5) from community summaries: detect communities with
  `nx.community.louvain_communities`, summarize each one with the LLM, then ask every summary for
  a partial answer and combine them (Microsoft GraphRAG's global search, simplified).
- Load the graph into Neo4j (Aura Free or Docker) and answer q4 with a hand-written Cypher query,
  then with Text2Cypher. Compare.

## Exercise 2: An agent that plans as a DAG

Read the tool docstrings in `exercise2/tools.py` first.

**Part A (25 min)** in `exercise2/planner.py`:
1. **Plan (8 min):** write `PLAN_PROMPT`.
2. **Validate (8 min):** implement `validate()`.
3. **Execute (9 min):** implement `execute()`.

Run `python -m exercise2.planner` (or `--request 2`, `--text "..."`). A good run prints generations
where independent steps ran together.

**Part B (10 min)** in `exercise2/tool_graph_agent.py`: fill `TOOL_GRAPH` and `candidates()`, then
compare `python -m exercise2.tool_graph_agent` with `--all-tools` on `avg_prompt_tokens` and `invalid_choices`.

**Stretch goal:** write each executed step's result back into the Exercise 1 graph as an event node
linked to the entities it touched, then ask what the agent has done about `ledger-service`.

## Sources

- [Graphs Meet AI Agents: Taxonomy, Progress, and Future Opportunities](https://arxiv.org/abs/2506.18019)
- [GraphRAG: Unlocking LLM discovery on narrative private data](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/) (Microsoft Research)
- [GraphRAG Field Guide: RAG patterns](https://neo4j.com/blog/developer/graphrag-field-guide-rag-patterns/) (Neo4j)
- [Using knowledge graphs to build GraphRAG applications with Amazon Bedrock and Amazon Neptune](https://aws.amazon.com/blogs/database/using-knowledge-graphs-to-build-graphrag-applications-with-amazon-bedrock-and-amazon-neptune/) (AWS)
- [Enterprise Knowledge Graph walkthrough](https://cloud.google.com/blog/products/ai-machine-learning/enterprise-knowledge-graph-walkthrough) (Google Cloud)

## Instructor notes (solutions repo only)

This repo is the student repo plus `solutions/` and `demos/`. Keep it private.

**Reference runs**

| What | Command |
| --- | --- |
| Opening experiment | `python -m exercise1.compare --vector-only --question q3` |
| Exercise 1 | `python -m exercise1.compare --solution` |
| Exercise 1 stretch (global question) | `python -m solutions.exercise1.communities` |
| Exercise 2 Part A | `python -m solutions.exercise2.planner` (`--request 2`, `--request 3`) |
| Exercise 2 Part B | `python -m solutions.exercise2.tool_graph_agent` and `--all-tools` |
| Exercise 2 stretch (graph memory) | `python -m solutions.exercise2.memory` |
| Block 1 demo | `python -m demos.block1_extraction_demo`, then `--resolve`, then `--resolve --draw` (needs matplotlib) |
| Part 2 Neo4j demo | `pip install neo4j`, set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` (free Aura instance or Docker), then `python -m demos.neo4j_demo`. No database: `--print` shows the Cypher |

**What to expect**

- Exercise 1: both retrievers handle q1 and q2; graph retrieval wins q3 and q4; q5 (global) needs
  community summaries. With TF-IDF embeddings, vector RAG's top 3 documents for q3, q4 and q5 miss
  most of the needed facts.
- q3 is answerable in 2 hops (auth-service, its dependents, their owners). Teams affected
  *transitively* need 3+ hops: a good prompt for the `--hops` discussion.
- Block 1 demo: three names for the auth service become three nodes; `--resolve` merges them into one.
- Cost: one full extraction is 18 short LLM calls; a full compare run is 10 more. Run everything once
  with your provider before class.
