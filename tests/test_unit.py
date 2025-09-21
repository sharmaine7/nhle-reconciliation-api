from src.matchers import RapidFuzzMatcher, TfidfMatcher
from src.utils import normalize_name, prop_match

def test_preprocess_string_removes_special_chars():
    input_str = " St. Paul's Church!! "
    expected = "st pauls church"
    assert normalize_name(input_str) == expected

def test_fuzzy_matcher_perfect_score():
    names = ["tower of london"]
    matcher = RapidFuzzMatcher(names_norm=names)
    q = normalize_name("Tower of London")
    scores = matcher.score(q)
    assert len(scores) == 1 and scores[0] == 1.0

def test_fuzzy_matcher_partial_score_reordered_words():
    names = ["london tower"]
    matcher = RapidFuzzMatcher(names_norm=names)
    q = normalize_name("Tower of London")
    score = matcher.score(q)[0]
    assert 0.70 <= score <= 1.0

def test_empty_query_scores_zero():
    names = ["any name here"]
    matcher = RapidFuzzMatcher(names_norm=names)
    q = normalize_name("")
    score = matcher.score(q)[0]
    assert score == 0.0

def test_tfidf_matcher_basic():
    names = ["tower of london", "the george inn"]
    m = TfidfMatcher(names)
    q = "george inn"
    score = m.score(q)
    assert score.shape == (2,)
    assert score[1] >= score[0]

def test_prop_match_exact_case_insensitive():
    row = {"grade": "II", "entry_number": "1021468"}
    props = [{"id": "grade", "v": "ii"}, {"id": "entry_number", "v": "1021468"}]
    assert prop_match(row, props) is True
