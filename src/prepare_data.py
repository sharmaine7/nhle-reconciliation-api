from pathlib import Path
import pandas as pd
from src.utils import normalize_name

RAW = Path(__file__).resolve().parents[1] / "data" / "nhle_raw.csv"
CLEAN = Path(__file__).resolve().parents[1] / "data" / "nhle_clean.csv"

KEEP_COLS = {
    "OBJECTID": "id",
    "Name": "name",
    "Grade": "grade",
    "List entry number": "entry_number",
    "NHLE link": "url",
}

def main() -> None:
    df = pd.read_csv(RAW, dtype=str, keep_default_na=False)
    df = df.rename(columns=KEEP_COLS)
    df = df[list(KEEP_COLS.values())].dropna(subset=["id", "name"])

    df["name_norm"] = df["name"].apply(normalize_name)

    if "url" not in df.columns or df["url"].eq("").all():
        base = "https://historicengland.org.uk/listing/the-list/list-entry/"
        df["url"] = df["entry_number"].apply(lambda x: f"{base}{x}" if x else "")

    for col in ["id", "name", "grade", "entry_number", "url", "name_norm"]:
        df[col] = df[col].astype(str)

    df.to_csv(CLEAN, index=False)
    print(f"Saved full {len(df)} rows to {CLEAN}")

if __name__ == "__main__":
    main()
