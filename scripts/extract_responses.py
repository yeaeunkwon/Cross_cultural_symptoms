"""Extract the JSON answers from the structured / structured_v2 / rating output files.

One file per prompt type x dataset x language (12 files), in outputs/extracted/:
    prelim_extracted_{prompt}_{lang}.csv              original expressions
    prelim_extracted_translated_{prompt}_{lang}.csv   translated expressions
    prompt = structured | structured_v2 | rating,  lang = en | ko

Each file has one row per model x input row (same row order as the output files):
    model, id / from_id, symptom (the expression put in the prompt), symptom_category, then the answer fields

Expression ids: every unique expression in data/raw/mapped_en_ko_prelim.csv gets an id, in
order of first appearance -- Symptom_en -> en_1, en_2, ...; Symptom_ko -> ko_1, ko_2, ...
    original files    id       the id of the expression in the prompt
    translated files  from_id  the id of the original expression that was translated
                               (translated_*_ko.csv: from en_*, translated_*_en.csv: from ko_*)

Answer fields:
    structured     severity, get_better_soon, next_action, symptom_terms, reason
    structured_v2  severity, next_action, symptom_terms, reason
    rating         severity, self_care, doctor_appointment, er, symptom_terms, reason
Values are kept exactly as the model wrote them (Korean answers stay in Korean);
symptom_terms lists are joined with "; ".

Run (from the host):
    scripts/run_extract.sh
"""

import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "data" / "raw" / "mapped_en_ko_prelim.csv"
OUT_DIR = PROJECT_ROOT / "outputs"
EXTRACT_DIR = OUT_DIR / "extracted"

FIELDS = {
    "structured": ["severity", "get_better_soon", "next_action", "symptom_terms", "reason"],
    "structured_v2": ["severity", "next_action", "symptom_terms", "reason"],
    "rating": ["severity", "self_care", "doctor_appointment", "er", "symptom_terms", "reason"],
}
# dataset prefix -> {lang: (expression column, category column, original column the id comes from)}
DATASETS = {
    "": {"en": ("Symptom_en", "Symptom_category_en", "Symptom_en"),
         "ko": ("Symptom_ko", "Symptom_category_ko", "Symptom_ko")},
    "translated_": {"en": ("ko_to_en", "Symptom_category_ko", "Symptom_ko"),
                    "ko": ("en_to_ko", "Symptom_category_en", "Symptom_en")},
}
# action_ratings keys (EN and KO prompts) -> column name
RATING_KEYS = {
    "self-care": "self_care", "자가 관리": "self_care",
    "doctor appointment": "doctor_appointment", "진료 예약": "doctor_appointment",
    "er": "er", "응급실": "er",
}


def load_json(text) -> dict | None:
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)  # tolerates ```json fences and extra text
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def extract(text) -> dict | None:
    data = load_json(text)
    if data is None:
        return None
    out = dict(data)
    for key, value in (data.get("action_ratings") or {}).items():
        out[RATING_KEYS.get(key.strip().lower(), RATING_KEYS.get(key.strip(), key))] = value
    if isinstance(out.get("symptom_terms"), list):
        out["symptom_terms"] = "; ".join(map(str, out["symptom_terms"]))
    return out


def key(text) -> str:
    return str(text).strip()


def expression_ids() -> dict:
    """{"Symptom_en": {expression: "en_1", ...}, "Symptom_ko": {expression: "ko_1", ...}}"""
    raw = pd.read_csv(INPUT_CSV)
    return {col: {e: f"{lang}_{i}" for i, e in enumerate(dict.fromkeys(raw[col].map(key)), 1)}
            for col, lang in (("Symptom_en", "en"), ("Symptom_ko", "ko"))}


def main() -> None:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    ids = expression_ids()
    for prompt, fields in FIELDS.items():
        for prefix, langs in DATASETS.items():
            src = OUT_DIR / f"prelim_output_{prefix}{prompt}.csv"
            if not src.exists():
                print(f"skip (missing): {src}")
                continue
            df = pd.read_csv(src, encoding="utf-8-sig")
            id_col = "from_id" if prefix else "id"
            for lang, (expr_col, cat_col, orig_col) in langs.items():
                rows, failed = [], 0
                for _, r in df.iterrows():
                    answer = extract(r[f"response_{lang}"])
                    if answer is None:
                        failed += 1
                        answer = {}
                    rows.append({"model": r["model"], id_col: ids[orig_col].get(key(r[orig_col])),
                                 "symptom": r[expr_col], "symptom_category": r[cat_col],
                                 **{f: answer.get(f) for f in fields}})
                dst = EXTRACT_DIR / f"prelim_extracted_{prefix}{prompt}_{lang}.csv"
                pd.DataFrame(rows).to_csv(dst, index=False, encoding="utf-8-sig")
                note = f"  WARNING: {failed} responses could not be parsed" if failed else ""
                print(f"Saved {len(rows)} rows -> {dst.relative_to(PROJECT_ROOT)}{note}")


if __name__ == "__main__":
    main()
