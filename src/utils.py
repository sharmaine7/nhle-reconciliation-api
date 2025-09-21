import re

# lowercase, trim, expand & -> and, remove punctuation & apostrophe
def normalize_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = s.replace("&", " and ")
    s = s.replace("'", "")
    s = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in s)
    s = " ".join(s.split())
    return s

# token level swaps (st -> saint, no -> number)
def apply_synonyms(qnorm: str) -> str:
    if not qnorm:
        return qnorm
    mapping = {"st": "saint", "no": "number"}
    return " ".join(mapping.get(t, t) for t in qnorm.split())


def _normalize_prop_key(raw) -> str:
    if raw is None:
        return ""
    k = str(raw).strip()

    # keep last token if URI or path like
    if "/" in k:
        k = k.rsplit("/", 1)[-1]

    # collapse spaces to underscores
    k = k.lower()
    k = k.replace("-", " ").replace(".", " ")
    k = "_".join(k.split()) 

    # map common aliases to name column
    aliases = {
        "list_entry_number": "entry_number",
        "entry no": "entry_number",
        "entry_number": "entry_number",
        "grade": "grade",
        "name": "name",
        "url": "url",
    }
    return aliases.get(k, k)

# common shapes accepted for a property value:
# raw string/number
# dicts eg: {'str':'II'} / {'id':'II'} / {'value':'II'}

def _extract_prop_value(v):
    if isinstance(v, dict):
        for key in ("str", "id", "value"):
            if key in v and v[key] is not None:
                return str(v[key])
        return ""
    return "" if v is None else str(v)

# exact property match for simple string fields
def prop_match(row, props) -> bool:
    if not props:
        return True
    for p in props:
        # accept several keys for the property id
        key_raw = p.get("id") or p.get("p") or p.get("pid") or p.get("property") or p.get("name")
        key = _normalize_prop_key(key_raw)

        # accept several keys for the value
        val_raw = p.get("v")
        if val_raw is None:
            val_raw = p.get("value")
        val = _extract_prop_value(val_raw).strip().lower()

        # ignore incomplete property specifiers
        if not key or val == "":
            continue

        if key not in row:
            return False

        if str(row[key]).strip().lower() != val:
            return False
    return True