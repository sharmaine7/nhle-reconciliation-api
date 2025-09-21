from src.matchers import CharTfidfMatcher
from src.utils import normalize_name

def test_char_tfidf_handles_saint_vs_st():
    names = [normalize_name("Church of St Mary")]
    m = CharTfidfMatcher(names)
    q = normalize_name("Church of Saint Mary")
    score = m.score(q)[0]
    assert score > 0.5
