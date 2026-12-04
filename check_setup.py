"""Run before class from the repo root: python check_setup.py"""
import sys

ok = True


def check(label, fn):
    global ok
    try:
        detail = fn()
        print(f"[ok]   {label}{': ' + detail if detail else ''}")
    except Exception as err:  # noqa: BLE001 - report every failure plainly
        ok = False
        print(f"[FAIL] {label}: {err}")


def python_version():
    if sys.version_info < (3, 11):
        raise RuntimeError(f"found {sys.version.split()[0]}")
    return sys.version.split()[0]


check("Python 3.11+", python_version)
check("networkx", lambda: __import__("networkx").__version__)
check("numpy", lambda: __import__("numpy").__version__)
check("pyyaml", lambda: __import__("yaml").__version__)

from common import llm  # noqa: E402
from common.data import load_corpus, load_questions  # noqa: E402

check("corpus", lambda: f"{len(load_corpus())} documents")
check("questions", lambda: f"{len(load_questions())} questions")


def provider():
    if not llm.PROVIDER:
        raise RuntimeError("set GEMINI_API_KEY (free from Google AI Studio), ANTHROPIC_API_KEY or OPENAI_API_KEY")
    return f"{llm.PROVIDER} / {llm.MODEL}"


check("LLM provider", provider)
if llm.PROVIDER:
    check("LLM call", lambda: llm.chat("Reply with the single word: ready", max_tokens=20).strip())


def embeddings():
    emb = llm.Embedder().fit([d["text"] for d in load_corpus()])
    vec = emb.embed(["who owns the ledger"])
    return f"{emb.backend}, dim {vec.shape[1]}"


check("embeddings", embeddings)
print("\nAll set." if ok else "\nFix the failures above before class.")
sys.exit(0 if ok else 1)
