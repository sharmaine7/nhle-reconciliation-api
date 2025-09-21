from pathlib import Path
from typing import Optional, Dict, List
import argparse
import shutil
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def find_project_root(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "src").is_dir() and (p / "eval").is_dir():
            return p
    return start.parent

def find_existing_fig_dir(start: Path) -> Optional[Path]:
    for p in [start] + list(start.parents):
        d = p / "fig"
        if d.is_dir():
            return d
    return None

def resolve_fig_dir(cli_fig_dir: Optional[str], here: Path, clean: bool) -> Path:
    out = Path(cli_fig_dir).resolve() if cli_fig_dir else (find_project_root(here) / "fig")
    out.mkdir(parents=True, exist_ok=True)
    if clean:
        for item in out.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
    print(f"[paths] Using fig dir: {out.resolve()}")
    return out


# data loading
def load_results(fp: Path) -> pd.DataFrame:
    if not fp.exists():
        raise FileNotFoundError(f"Missing file: {fp}")
    df = pd.read_csv(fp, dtype=str).fillna("")
    df["rank_num"] = pd.to_numeric(df["rank"], errors="coerce") if "rank" in df.columns else pd.Series([pd.NA] * len(df), dtype="Float64")
    if "difficulty" not in df.columns or df["difficulty"].eq("").all():
        df["difficulty"] = "all"
    return df

def compute_metrics(df: pd.DataFrame, topk: int) -> dict:
    total = len(df)
    top1 = (df["rank_num"] == 1).sum() / total if total else 0.0
    topk_rate = (df["rank_num"].le(topk)).sum() / total if total else 0.0
    miss = df["rank_num"].isna().sum() / total if total else 0.0
    return {"total": total, "top1": top1, f"top{topk}": topk_rate, "miss": miss}

def metrics_by_difficulty(df: pd.DataFrame, topk: int) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for d in sorted(df["difficulty"].unique(), key=lambda x: (x != "all", x)):
        out[d] = compute_metrics(df[df["difficulty"] == d], topk=topk)
    if len(out) > 1 or "all" not in out:
        out["overall"] = compute_metrics(df, topk=topk)
    return out

def save_metrics_table(metrics_all: Dict[str, Dict[str, dict]], eval_dir: Path, topk: int) -> Path:
    rows = []
    topk_key = f"top{topk}"
    for algo, by_diff in metrics_all.items():
        for difficulty, m in by_diff.items():
            rows.append({
                "algo": algo,
                "difficulty": difficulty,
                "total": m["total"],
                "top1": f"{m['top1']:.3f}",
                topk_key: f"{m[topk_key]:.3f}",
                "miss": f"{m['miss']:.3f}",
            })
    out = pd.DataFrame(rows)
    out_path = eval_dir / f"metrics_summary_top{topk}.csv"
    out.to_csv(out_path, index=False)
    print(f"[write] {out_path}")
    return out_path

def find_result_file_for_algo(algo: str, here_eval: Path, topk: int) -> Optional[Path]:
    prefs = [
        here_eval / f"eval_results_{algo}_all_top{topk}.csv",
        here_eval / f"eval_results_{algo}_top{topk}.csv",
        here_eval / f"eval_results_{algo}_all.csv",
        here_eval / f"eval_results_{algo}.csv",
    ]
    for fp in prefs:
        if fp.exists():
            return fp
    return None


# plotting
def plot_overview_per_difficulty(metrics_all: Dict[str, Dict[str, dict]], out_dir_fig: Path, topk: int, per_diff: bool) -> None:
    topk_key = f"top{topk}"
    algos = sorted(metrics_all.keys())

    # overall
    if any("overall" in by_diff for by_diff in metrics_all.values()):
        algos_overall = [a for a in algos if "overall" in metrics_all[a]]
        top1_vals = [metrics_all[a]["overall"]["top1"] for a in algos_overall]
        topk_vals = [metrics_all[a]["overall"][topk_key] for a in algos_overall]

        fig = plt.figure(figsize=(8, 5))
        x = list(range(len(algos_overall))); width = 0.35
        plt.bar([i - width/2 for i in x], top1_vals, width, label="Top-1")
        plt.bar([i + width/2 for i in x], topk_vals, width, label=f"Top-{topk}")
        plt.xticks(x, [a.upper() for a in algos_overall])
        plt.ylim(0, 1); plt.ylabel("Proportion of queries")
        plt.title(f"Performance by algorithm (overall) — Top-1 / Top-{topk}")
        plt.legend(loc="best"); plt.tight_layout()
        out_path = out_dir_fig / "implementation_results_overall.png"
        plt.savefig(out_path, dpi=180); plt.close(fig)
        print(f"[write] {out_path}")

    if not per_diff:
        return

    # per-difficulty (optional)
    diffs: List[str] = sorted({d for by_diff in metrics_all.values() for d in by_diff.keys() if d not in ("overall", "all")}) or ["all"]
    for d in diffs:
        algos_d = [a for a in algos if d in metrics_all[a]]
        if not algos_d:
            continue
        top1_vals = [metrics_all[a][d]["top1"] for a in algos_d]
        topk_vals = [metrics_all[a][d][topk_key] for a in algos_d]

        fig = plt.figure(figsize=(8, 5))
        x = list(range(len(algos_d))); width = 0.35
        plt.bar([i - width/2 for i in x], top1_vals, width, label="Top-1")
        plt.bar([i + width/2 for i in x], topk_vals, width, label=f"Top-{topk}")
        plt.xticks(x, [a.upper() for a in algos_d])
        plt.ylim(0, 1); plt.ylabel("Proportion of queries")
        plt.title(f"Performance by algorithm (difficulty={d}) — Top-1 / Top-{topk}")
        plt.legend(loc="best"); plt.tight_layout()
        out_path = out_dir_fig / f"implementation_results_d{d}.png"
        plt.savefig(out_path, dpi=180); plt.close(fig)
        print(f"[write] {out_path}")


def plot_rank_distribution_blend(df_blend: pd.DataFrame, out_dir_fig: Path) -> None:
    diffs = sorted(df_blend["difficulty"].unique())
    for d in diffs:
        sub = df_blend[df_blend["difficulty"] == d]
        counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}; misses = 0
        for v in sub["rank_num"]:
            if pd.isna(v): misses += 1
            else:
                r = int(v); counts[5] += 1 if r >= 5 else 0
                if 1 <= r <= 4: counts[r] += 1
        labels = ["1", "2", "3", "4", "5+", "miss"]
        vals = [counts[1], counts[2], counts[3], counts[4], counts[5], misses]

        fig = plt.figure(figsize=(8, 5))
        plt.bar(labels, vals)
        plt.ylabel("Query count")
        plt.title(f"Rank distribution (blend, difficulty={d})")
        plt.tight_layout()
        out_path = out_dir_fig / f"blend_rank_distribution_d{d}.png"
        plt.savefig(out_path, dpi=180); plt.close(fig)
        print(f"[write] {out_path}")


# command line interface (cli)
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig-dir", default=None, help="Directory to save figures")
    parser.add_argument("--plot-topk", type=int, default=5, help="K for Top-K")
    parser.add_argument("--per-difficulty", action="store_true", help="Also plot per-difficulty charts")
    parser.add_argument("--rankdist", action="store_true", help="Also plot rank distribution (blend)")
    parser.add_argument("--clean", action="store_true", help="Clean figure directory before writing")
    args = parser.parse_args()

    here_eval = Path(__file__).resolve().parent
    out_dir_fig = resolve_fig_dir(args.fig_dir, here_eval, args.clean)

    data: Dict[str, pd.DataFrame] = {}
    for algo in ["blend", "fuzz", "tfidf"]:
        fp = find_result_file_for_algo(algo, here_eval, topk=args.plot_topk)
        if fp:
            data[algo] = load_results(fp)

    if "blend" not in data:
        raise RuntimeError("Missing blend results. Run eval_run.py for --algo blend first.")

    metrics_all = {algo: metrics_by_difficulty(df, topk=args.plot_topk) for algo, df in data.items()}
    save_metrics_table(metrics_all, here_eval, topk=args.plot_topk)

    plot_overview_per_difficulty(metrics_all, out_dir_fig, topk=args.plot_topk, per_diff=args.per_difficulty)
    if args.rankdist:
        plot_rank_distribution_blend(data["blend"], out_dir_fig)

if __name__ == "__main__":
    main()