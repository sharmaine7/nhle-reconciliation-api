from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "nhle_clean.csv"

INCLUDE_THRESHOLD = 0.75
STRONG_THRESHOLD = 0.90
DEFAULT_ALGO = "blend"

LISTED_BUILDING_TYPE = {"id": "/listed-building", "name": "Listed Building"}