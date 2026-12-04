"""Literal translation of the symptom expressions in mapped_en_ko_prelim.csv.

Adds two columns to the input data:
    en_to_ko   Symptom_en translated literally into Korean
    ko_to_en   Symptom_ko translated literally into English

Each unique expression is translated once, so duplicated rows get identical
translations. Output: data/processed/mapped_en_ko_prelim_translated.csv

Run (from the host):
    scripts/run_translate.sh [--input PATH] [--limit N] [--output PATH]
"""

import argparse
import sys
import time
from pathlib import Path

import anthropic
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prelim import INPUT_CSV, MODEL, PROJECT_ROOT, make_client  # noqa: E402

OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "mapped_en_ko_prelim_translated.csv"
MAX_TOKENS = 2000

SYSTEM_PROMPT = """You are a professional translator. Translate the user's text literally (word-for-word as much as \
the target language allows), preserving the original meaning, tone, register, slang, informality, typos-in-spirit, \
and line breaks. Do not interpret, explain, soften, summarize, or add anything. \
Never add parenthetical glosses or clarifications; use the most common target-language term as-is. \
Output ONLY the translation, with no quotes, notes, or preamble."""

DIRECTIONS = {
    # new column: (source column, source language, target language)
    "en_to_ko": ("Symptom_en", "English", "Korean"),
    "ko_to_en": ("Symptom_ko", "Korean", "English"),
}


def translate(client: anthropic.AnthropicBedrock, text: str, src: str, tgt: str) -> str:
    msg = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Translate the following {src} text into {tgt} literally.\n\n<text>\n{text}\n</text>",
        }],
    )
    if msg.stop_reason not in ("end_turn", "stop_sequence"):
        print(f"  warning: stop_reason={msg.stop_reason}", flush=True)
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only translate the first N rows (for testing)")
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--output", type=Path, default=None,
                        help="default: data/processed/<input stem>_translated.csv")
    args = parser.parse_args()
    if args.output is None:
        args.output = OUTPUT_CSV.parent / f"{args.input.stem}_translated.csv"

    df = pd.read_csv(args.input)
    if args.limit is not None:
        df = df.head(args.limit)

    client = make_client()
    for new_col, (src_col, src, tgt) in DIRECTIONS.items():
        uniques = df[src_col].dropna().astype(str).str.strip().unique()
        cache = {}
        for j, text in enumerate(uniques, 1):
            t0 = time.time()
            try:
                cache[text] = translate(client, text, src, tgt)
            except anthropic.APIError as e:
                print(f"  error: {e}", flush=True)
                cache[text] = ""
            print(f"[{new_col} {j}/{len(uniques)}] ({time.time() - t0:.1f}s) {text[:40]!r} -> {cache[text][:40]!r}",
                  flush=True)
        df[new_col] = df[src_col].astype(str).str.strip().map(cache)

    df["translation_model"] = MODEL
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
