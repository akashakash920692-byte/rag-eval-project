import json
import time
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from retrieve import retrieve

GOLDEN_PATH = Path("eval/golden_set.jsonl")


def main() -> None:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"Missing {GOLDEN_PATH}")

    with GOLDEN_PATH.open("r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    modes = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    print(f"{'Mode':<16} | {'Hit@5':<6} | {'MRR@5':<6} | {'Avg ms':<8}")
    print("-" * 48)

    for mode in modes:
        hits = 0
        mrr_total = 0.0
        start = time.perf_counter()

        for item in dataset:
            results = retrieve(item["query"], mode=mode, top_n=5)
            expected_kw = item["expected_keyword"].lower()

            rank_found = None
            for rank, res in enumerate(results, start=1):
                if expected_kw in res.node.get_content().lower():
                    rank_found = rank
                    break

            if rank_found is not None:
                hits += 1
                mrr_total += 1.0 / rank_found

        avg_ms = ((time.perf_counter() - start) / max(len(dataset), 1)) * 1000
        hit_rate = hits / max(len(dataset), 1)
        mrr = mrr_total / max(len(dataset), 1)
        print(f"{mode:<16} | {hit_rate:<6.2f} | {mrr:<6.2f} | {avg_ms:<8.1f}")


if __name__ == "__main__":
    main()
