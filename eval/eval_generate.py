import argparse
import random
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "nhle_clean.csv"
OUT_DIR = Path(__file__).resolve().parent

_NEAR = {
    "q":"w","w":"qe","e":"wr","r":"et","t":"ry","y":"tu","u":"yi","i":"uo","o":"ip","p":"o",
    "a":"sq","s":"adw","d":"sfe","f":"dgr","g":"fht","h":"gjy","j":"hku","k":"jli","l":"k",
    "z":"xs","x":"zcd","c":"xvf","v":"cbg","b":"vnh","n":"bjm","m":"n",
}
_NUM_WORDS = {"0":"zero","1":"one","2":"two","3":"three","4":"four","5":"five","6":"six","7":"seven","8":"eight","9":"nine"}
_WORD_NUMS = {v: k for k, v in _NUM_WORDS.items()}

def typo(s: str) -> str:
    if len(s) < 5:
        return s
    r = random.random(); i = random.randrange(len(s))
    if r < 0.33:
        return s[:i] + s[i+1:]
    elif r < 0.66:
        if i + 1 < len(s):
            t = list(s); t[i], t[i+1] = t[i+1], t[i]
            return "".join(t)
        return s
    else:
        ch = s[i].lower()
        return s[:i] + random.choice(list(_NEAR.get(ch, ch))) + s[i+1:] if ch in _NEAR else s

def flip_and_amp(s: str) -> str:
    if " and " in s and random.random() < 0.5:
        return s.replace(" and ", " & ")
    if " & " in s and random.random() < 0.5:
        return s.replace(" & ", " and ")
    return s

def saint_flip_tokens(tokens):
    out = []
    for t in tokens:
        if t == "st" and random.random() < 0.5: out.append("saint")
        elif t == "saint" and random.random() < 0.5: out.append("st")
        else: out.append(t)
    return out

def digit_word_flips(tokens):
    out = []
    for t in tokens:
        if t.isdigit() and len(t) == 1 and random.random() < 0.5: out.append(_NUM_WORDS.get(t, t))
        elif t in _WORD_NUMS and random.random() < 0.5: out.append(_WORD_NUMS[t])
        else: out.append(t)
    return out

def hard_perturb(name: str, difficulty: int) -> str:
    s = str(name).lower().replace(",", " ")
    s = re.sub(r"\s+", " ", s).strip()
    toks = s.split()
    toks = saint_flip_tokens(toks)
    toks = digit_word_flips(toks)

    drop = {"the","of","and","in","at","on","to","for","with","no"}
    if difficulty >= 2 and len(toks) > 3:
        toks = [t for t in toks if not (t in drop and random.random() < 0.5)]

    if difficulty >= 3 and len(toks) >= 3 and random.random() < 0.4:
        j = random.randrange(len(toks))
        if random.random() < 0.5: toks.insert(j, toks[j])
        else: del toks[j]

    if len(toks) > 1:
        random.shuffle(toks)
    s = " ".join(toks)
    s = flip_and_amp(s)

    if difficulty >= 2:
        s = s.replace(" ", "  ") if random.random() < 0.5 else s
        if random.random() < 0.4: s = s.replace("'", "")
        if random.random() < 0.4: s = s.replace("-", " ")

    if difficulty >= 3 and random.random() < 0.8:
        s = typo(s)
    return re.sub(r"\s+", " ", s).strip()

def build_queries(df: pd.DataFrame, n: int, seed: int, difficulty: int) -> pd.DataFrame:
    sample = df.sample(min(n, len(df)), random_state=seed)
    rows = []
    for _, r in sample.iterrows():
        rows.append({
            "query": hard_perturb(r.get("name", ""), difficulty),
            "name": r.get("name", ""),
            "grade": (r.get("grade", "") if pd.notna(r.get("grade", "")) else ""),
            "entry_number": (r.get("entry_number", "") if pd.notna(r.get("entry_number", "")) else ""),
            "difficulty": difficulty,
        })
    return pd.DataFrame(rows, columns=["query", "name", "grade", "entry_number", "difficulty"])

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="Queries per difficulty")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--difficulties", type=int, nargs="+", default=[3], choices=[1, 2, 3],
                    help="Which difficulties to sample (default: [3])")
    ap.add_argument("--all-variants", action="store_true",
                    help="Also write per-difficulty CSVs and the combined *_all.csv")
    args = ap.parse_args()

    random.seed(args.seed)
    df = pd.read_csv(SRC, dtype=str, low_memory=False).fillna("")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    parts = []
    for d in args.difficulties:
        part = build_queries(df, n=args.n, seed=args.seed + d, difficulty=d)
        parts.append(part)
        if args.all_variants:
            p = OUT_DIR / f"eval_queries_d{d}.csv"
            part.to_csv(p, index=False)
            print(f"Wrote {len(part)} rows to {p}")

    all_df = pd.concat(parts, ignore_index=True)
    hardest = all_df[all_df["difficulty"] == max(args.difficulties)].drop(columns=["difficulty"])
    hardest = hardest[["query", "name", "grade", "entry_number"]]
    legacy = OUT_DIR / "eval_queries.csv"
    hardest.to_csv(legacy, index=False)
    print(f"Wrote {len(hardest)} rows to {legacy}")

    if args.all_variants:
        all_path = OUT_DIR / "eval_queries_all.csv"
        all_df.to_csv(all_path, index=False)
        print(f"Wrote combined {len(all_df)} rows to {all_path}")

if __name__ == "__main__":
    main()