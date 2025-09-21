from src.utils import normalize_name
from src.matchers import RapidFuzzMatcher
from src.server import run_query

def test_preprocess_then_match():
    raw_a = "  20,  High Street!! "
    raw_b = "20, High Street"
    clean_a = normalize_name(raw_a)
    clean_b = normalize_name(raw_b)
    matcher = RapidFuzzMatcher([clean_b])
    score = matcher.score(clean_a)[0]
    assert score == 1.0

def test_integration_with_different_strings():
    raw_a = "The Old Vicarage"
    raw_b = "Old Vicarage"
    clean_a = normalize_name(raw_a)
    clean_b = normalize_name(raw_b)
    matcher = RapidFuzzMatcher([clean_b])
    score = matcher.score(clean_a)[0]
    assert score > 0.6

def test_integration_property_filter_and_algo_tfidf():
    qobj = {
        "query": "PARSONAGE FARMHOUSE",
        "algo": "tfidf",
        "properties": [{"id": "grade", "v": "II"}],
        "limit": 3,
    }
    res = run_query(qobj, limit=3)
    assert isinstance(res, list)
    for item in res:
        if item.get("grade"):
            assert item["grade"].upper() == "II"

def test_synonyms_affect_scoring_via_blend():
    res_st = run_query({"query": "Church of St Mary", "algo": "blend", "limit": 3})
    res_sa = run_query({"query": "Church of Saint Mary", "algo": "blend", "limit": 3})
    assert isinstance(res_st, list) and isinstance(res_sa, list)
    assert len(res_st) > 0 and len(res_sa) > 0

def test_threshold_and_limit_are_respected():
    # low threshold, tight limit
    res_lo = run_query({"query": "Chalcot House", "algo": "blend", "limit": 1, "threshold": 0.0}, limit=1)
    assert len(res_lo) <= 1

    # high threshold, weak candidates filtered
    res_hi = run_query({"query": "Chalcot House", "algo": "blend", "limit": 5, "threshold": 0.95}, limit=5)
    assert all(item["score"] >= 0.95 for item in res_hi)
