from pathlib import Path
from typing import Optional
import argparse
import json
import pandas as pd
import requests

API = "http://127.0.0.1:5001/reconcile"
TOP_K_DEFAULT = 5

# reconciliation API called once and result list returned
def call_api(query: str, algo: str, topk: int, threshold: Optional[float]):
    qobj = {"query": query, "algo": algo, "limit": topk}
    if threshold is not None:
        qobj["threshold"] = float(threshold)
    r = requests.get(API, params={"query": json.dumps(qobj)}, timeout=15)
    r.raise_for_status()
    data = r.json()
    key = next(iter(data.keys()))
    return data[key]["result"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["blend", "fuzz", "tfidf"], default="blend", help="Algorithm to evaluate")
    parser.add_argument("--topk", type=int, default=TOP_K_DEFAULT, help="Top-K cutoff")
    parser.add_argument(
        "--queries",
        type=str,
        default=str(Path(__file__).resolve().parent / "eval_queries.csv"),
        help="Path to queries CSV (columns: query,name[,grade,entry_number][,difficulty])",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override include threshold, e.g., 0.0")
    args = parser.parse_args()

    qpath = Path(args.queries).resolve()
    df = pd.read_csv(qpath, dtype=str).fillna("")
    if "query" not in df or "name" not in df:
        raise ValueError("Queries CSV must have at least: query,name")
    if "difficulty" not in df.columns:
        df["difficulty"] = ""

    total = 0
    top1 = 0
    topk_hits = 0
    rows = []

    for _, row in df.iterrows():
        q = row["query"].strip()
        expected = row["name"].strip()
        difficulty = row["difficulty"]

        try:
            results = call_api(q, algo=args.algo, topk=args.topk, threshold=args.threshold)
            err = ""
        except Exception as e:
            results, err = [], str(e)

        names = [r.get("name", "") for r in results]

        expected_norm = expected.lower().strip()
        names_norm = [n.lower().strip() for n in names]
        rank = names_norm.index(expected_norm) + 1 if expected_norm in names_norm else None

        total += 1
        if rank == 1:
            top1 += 1
            topk_hits += 1
        elif rank is not None and rank <= args.topk:
            topk_hits += 1

        rows.append(
            {
                "algo": args.algo,
                "difficulty": difficulty,
                "query": q,
                "expected_name": expected,
                "returned_names": " | ".join(names),
                "rank": rank if rank is not None else "",
                "error": err,
            }
        )

    p1 = top1 / total if total else 0.0
    pk = topk_hits / total if total else 0.0
    print(f"[{args.algo}] File: {qpath.name}  Total: {total}")
    print(f"[{args.algo}] Top-1 accuracy: {p1:.3f}")
    print(f"[{args.algo}] Top-{args.topk} recall: {pk:.3f}")

    suffix = "_all" if df["difficulty"].ne("").any() else ""
    out_path = qpath.with_name(f"eval_results_{args.algo}{suffix}_top{args.topk}.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[{args.algo}] Saved per-query details to {out_path}")


if __name__ == "__main__":
    main()