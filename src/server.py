import json
import logging

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from urllib.parse import quote

from src.matchers import CharTfidfMatcher, RapidFuzzMatcher, TfidfMatcher
from src.settings import (
    DATA,
    DEFAULT_ALGO,
    INCLUDE_THRESHOLD,
    LISTED_BUILDING_TYPE,
    STRONG_THRESHOLD,
)
from src.utils import apply_synonyms, normalize_name, prop_match

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

df = pd.read_csv(
    DATA,
    dtype={"id": str, "name": str, "grade": str, "entry_number": str, "url": str},
    keep_default_na=False,
    low_memory=False,
)
if df.empty or "name_norm" not in df.columns:
    raise ValueError("Invalid or empty heritage data file")

if "name_norm" not in df.columns:
    df["name_norm"] = df["name"].apply(normalize_name)
else:
    df["name_norm"] = df["name_norm"].astype(str)

# matchers
fuzz_matcher = RapidFuzzMatcher(df["name_norm"].tolist())
tfidf_matcher = TfidfMatcher(df["name_norm"].tolist())
char_matcher = CharTfidfMatcher(df["name_norm"].tolist())

def choose_matcher(algo: str):
    if algo == "tfidf":
        return tfidf_matcher
    if algo == "char":
        return char_matcher
    if algo == "fuzz":
        return fuzz_matcher
    raise ValueError(f"Unknown matcher algorithm: {algo}")

def _row_url(row) -> str:
    base = "https://historicengland.org.uk/listing/the-list/list-entry/"
    entry = (row.get("entry_number") or "").strip()
    row_url = (row.get("url") or "").strip()
    if not row_url and entry:
        row_url = f"{base}{quote(entry)}"
    return row_url

def make_candidate(row, score: float) -> dict:
    row_url = _row_url(row)
    return {
        "id": row_url,
        "name": row["name"],
        "score": float(score),
        "match": bool(score >= STRONG_THRESHOLD),
        "type": [LISTED_BUILDING_TYPE],
        "entry_number": str(row["entry_number"]) if pd.notna(row.get("entry_number")) else None,
        "grade": str(row["grade"]) if pd.notna(row.get("grade")) else None,
        "uri": row_url,
    }

def service_manifest(base_url: str) -> dict:
    return {
        "name": "NHLE Reconciliation Service",
        "identifierSpace": "https://historicengland.org.uk/listing/the-list/list-entry/",
        "schemaSpace": "https://example.org/schema/nhle",
        "defaultTypes": [LISTED_BUILDING_TYPE],
        "view": {"url": "{{id}}"},
        "suggest": {
            "entity": {"service_url": base_url, "service_path": "/suggest/entity"},
            "type": {"service_url": base_url, "service_path": "/suggest/type"},
            "property": {"service_url": base_url, "service_path": "/suggest/property"},
        },
        "versions": ["0.2", "1.0-draft"],
        "documentation": "https://reconciliation-api.github.io/specs/1.0-draft/",
        "serviceVersion": "0.1",
    }

def run_query(qobj: dict, limit: int = 5) -> list:
    query = qobj.get("query") or qobj.get("q") or ""
    algo = (qobj.get("algo") or DEFAULT_ALGO).lower()
    props = qobj.get("properties") or []
    limit = int(qobj.get("limit") or limit)
    include_thresh = float(qobj.get("threshold")) if "threshold" in qobj else INCLUDE_THRESHOLD

    qnorm = normalize_name(query)
    if not qnorm:
        return []

    prop_mask = df.apply(lambda r: prop_match(r, props), axis=1) if props else pd.Series([True] * len(df), index=df.index)
    candidates = df[prop_mask].copy()
    if candidates.empty:
        return []

    if algo == "blend":
        s_fuzz = fuzz_matcher.score(qnorm)
        s_char = char_matcher.score(qnorm)
        qsyn = apply_synonyms(qnorm)
        if qsyn != qnorm:
            s_fuzz = np.maximum(s_fuzz, fuzz_matcher.score(qsyn))
            s_char = np.maximum(s_char, char_matcher.score(qsyn))
        scores_full = np.maximum(s_fuzz, s_char)
    else:
        matcher = choose_matcher(algo)
        scores_full = matcher.score(qnorm)
        qsyn = apply_synonyms(qnorm)
        if qsyn != qnorm:
            scores_full = np.maximum(scores_full, matcher.score(qsyn))

    if props:
        bonus = np.where(prop_mask.to_numpy(), 0.05, 0.0)
        scores_full = np.clip(scores_full + bonus, 0.0, 1.0)

    scores = scores_full[candidates.index]
    candidates = candidates.assign(_score=scores)
    candidates = candidates[candidates["_score"] >= include_thresh]
    candidates = candidates.sort_values(["_score", "name"], ascending=[False, True]).head(limit)

    return [make_candidate(r, r["_score"]) for _, r in candidates.iterrows()]

@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept, X-Requested-With"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp

@app.route("/", methods=["GET", "POST"])
def index():
    base = request.host_url.rstrip("/")
    return jsonify(service_manifest(base))

@app.route("/reconcile", methods=["GET", "POST"])
def reconcile():
    if request.method == "GET" and not request.args.get("query") and not request.args.get("queries"):
        base = request.host_url.rstrip("/")
        return jsonify(service_manifest(base))

    queries = None

    if request.method == "POST":
        if request.is_json:
            data = request.get_json(silent=True) or {}
            queries = data.get("queries")
            if queries is None and "query" in data:
                queries = {"q0": {"query": data.get("query")}}
        else:
            q_form = request.form.get("queries") or request.form.get("query")
            if q_form:
                try:
                    loaded = json.loads(q_form)
                    if isinstance(loaded, dict):
                        if "queries" in loaded:
                            queries = loaded["queries"]
                        elif "query" in loaded:
                            queries = {"q0": loaded}
                        else:
                            queries = loaded
                except Exception:
                    queries = {"q0": {"query": q_form}}

    if queries is None:
        queries_param = request.args.get("queries")
        if queries_param:
            try:
                queries = json.loads(queries_param)
            except Exception:
                return jsonify({"error": "Invalid queries parameter"}), 400
        else:
            q = request.args.get("query")
            if q:
                if q.strip().startswith("{"):
                    try:
                        qobj = json.loads(q)
                    except Exception:
                        return jsonify({"error": "Invalid query JSON"}), 400
                    queries = {"q0": qobj}
                else:
                    queries = {"q0": {"query": q}}
            else:
                base = request.host_url.rstrip("/")
                return jsonify(service_manifest(base))

    results = {key: {"result": run_query(qobj)} for key, qobj in (queries or {}).items()}
    return jsonify(results)

@app.route("/suggest/entity", methods=["GET"])
def suggest_entity():
    prefix = request.args.get("prefix", "").strip()
    if not prefix:
        return jsonify({"result": []})
    qnorm = normalize_name(prefix)
    scores = fuzz_matcher.score(qnorm)
    top = df.assign(_score=scores).sort_values("_score", ascending=False).head(5)
    out = []
    for _, r in top.iterrows():
        row_url = _row_url(r)
        out.append({"id": row_url, "name": r["name"], "description": r.get("grade", "")})
    return jsonify({"result": out})

@app.route("/suggest/type", methods=["GET"])
def suggest_type():
    return jsonify({"result": [LISTED_BUILDING_TYPE]})

@app.route("/suggest/property", methods=["GET"])
def suggest_property():
    props = [{"id": "grade", "name": "Grade"}, {"id": "entry_number", "name": "List entry number"}]
    q = (request.args.get("prefix") or "").lower()
    if q:
        props = [p for p in props if q in p["name"].lower() or q in p["id"]]
    return jsonify({"result": props})

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 5001
    print(f"\nNHLE Reconciliation Service listening at http://{host}:{port}/reconcile")
    app.run(debug=True, host=host, port=port)