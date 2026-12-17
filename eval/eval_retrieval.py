"""Étape ④ : évalue le retriever seul (pas le LLM).

Usage : python eval/eval_retrieval.py
Pour chaque question on connaît le(s) fichier(s) source attendu(s).
- recall@k : la bonne source est-elle dans les k premiers chunks ?
- MRR      : moyenne de 1/rang du premier bon chunk (0 si absent du top K_MAX)
- IC 95 %  : bootstrap sur recall@4 (rééchantillonnage des questions)
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_chain import get_retriever  # noqa: E402

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("eval/results.csv")
K_VALUES = [1, 2, 4, 8]
K_MAX = max(K_VALUES)


def first_hit_rank(sources: list[str], expected: list[str]) -> int | None:
    """Rang (1, 2, ...) du premier chunk dont la source est attendue, sinon None."""
    for rank, src in enumerate(sources, start=1):
        if src in expected:
            return rank
    return None


def bootstrap_ci(values: list[int], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    cases = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    retriever = get_retriever(k=K_MAX)

    rows = []
    for c in cases:
        sources = [d.metadata["source"] for d in retriever.invoke(c["question"])]
        rank = first_hit_rank(sources, c["sources"])
        rows.append({"question": c["question"], "expected": "|".join(c["sources"]),
                     "rank": rank or "", "top_sources": "|".join(sources)})
        print(f"rang {rank or '-':>2} | {c['question'][:60]}")

    ranks = [r["rank"] or None for r in rows]
    n = len(ranks)
    print(f"\n{n} questions")
    for k in K_VALUES:
        hits = [1 if r and r <= k else 0 for r in ranks]
        print(f"recall@{k} = {sum(hits) / n:.2f}")
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"MRR@{K_MAX} = {mrr:.2f}")
    hits4 = [1 if r and r <= 4 else 0 for r in ranks]
    lo, hi = bootstrap_ci(hits4)
    print(f"recall@4 IC 95 % (bootstrap) = [{lo:.2f}, {hi:.2f}]")

    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Détail par question : {RESULTS}")


if __name__ == "__main__":
    main()
