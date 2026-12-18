import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from retriever import load_seed_notes, search


def metrics(ranked, relevant, k):
    ranks = [i for i, doc in enumerate(ranked[:k], 1) if doc in relevant]
    return {
        "precision": len(ranks) / k,
        "recall": len(ranks) / len(relevant),
        "mrr": 1 / ranks[0] if ranks else 0
    }


def average(rows, k):
    return {
        name: round(mean(row["metrics"][k][name] for row in rows), 6)
        for name in ("precision", "recall", "mrr")
    }


def main():
    documents = load_seed_notes()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    positive = []
    negative = []

    with (HERE / "details.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            ranked = [hit["id"] for hit in search(case["query"], documents, k=5)]
            relevant = case["relevant"]
            row = {**case, "retrieved": ranked}
            if relevant:
                row["metrics"] = {k: metrics(ranked, relevant, k) for k in (1, 3, 5)}
                positive.append(row)
            else:
                negative.append(row)
            print(json.dumps(row, ensure_ascii=False), file=log)

    groups = sorted({row["type"] for row in positive})
    results = {
        "documents": len(documents),
        "queries": len(cases),
        "metrics": {k: average(positive, k) for k in (1, 3, 5)},
        "metrics_by_type_at_3": {
            group: average([row for row in positive if row["type"] == group], 3)
            for group in groups
        },
        "negative_empty_rate": round(mean(not row["retrieved"] for row in negative), 6)
    }
    report = json.dumps(results, indent=2)
    (HERE / "results.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
