import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest
import pandas as pd
from src import server
from src.utils import normalize_name
from src.matchers import RapidFuzzMatcher, TfidfMatcher, CharTfidfMatcher

@pytest.fixture(scope="session", autouse=True)
def _seed_small_dataset():
    # minimal, stable dataset used across tests
    rows = [
        {"id":"1", "name":"Chalcot House",           "grade":"II",  "entry_number":"1000001", "url":""},
        {"id":"2", "name":"20 High Street",          "grade":"II",  "entry_number":"1000002", "url":""},
        {"id":"3", "name":"Church of St Mary",       "grade":"I",   "entry_number":"1000003", "url":""},
        {"id":"4", "name":"Old Vicarage",            "grade":"II*", "entry_number":"1000004", "url":""},
        {"id":"5", "name":"Parsonage Farmhouse",     "grade":"II",  "entry_number":"1000005", "url":""},
    ]
    df = pd.DataFrame(rows)
    df["name_norm"] = df["name"].map(normalize_name)

    # patch the server's dataframe and matchers
    server.df = df
    server.fuzz_matcher  = RapidFuzzMatcher(df["name_norm"].tolist())
    server.tfidf_matcher = TfidfMatcher(df["name_norm"].tolist())
    server.char_matcher  = CharTfidfMatcher(df["name_norm"].tolist())
