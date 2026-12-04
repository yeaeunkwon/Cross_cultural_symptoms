#!/usr/bin/env bash
# Arthritis experiment: 3 models x 3 prompt styles, original dataset first, then translated.
# Prompt styles run in parallel (separate files); models run sequentially per file.
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS=(claude-sonnet-5 gpt-5.6-luna google.gemma-4-31b)
LOG=outputs/logs/arthritis; mkdir -p "$LOG"
declare -A SUFFIX=([free]="" [structured]="_structured_v2" [rating]="_rating")

run_style() {  # dataset_tag style input en_col ko_col
    local tag=$1 style=$2 input=$3 en=$4 ko=$5
    local out="outputs/arthritis_output${tag}${SUFFIX[$style]}.csv"
    for m in "${MODELS[@]}"; do
        scripts/run_prelim.sh --quiet --model "$m" --prompt-style "$style" \
            --input "$input" --en-col "$en" --ko-col "$ko" --output "$out" \
            >> "$LOG/${tag:-_original}_${style}_${m}.log" 2>&1 \
            && echo "done: $out $m" || echo "FAILED: $out $m"
    done
}

for style in free structured rating; do
    run_style "" "$style" data/raw/mapped_en_ko_prelim_arthritis.csv Symptom_en Symptom_ko &
done; wait
echo "=== original dataset finished ==="
for style in free structured rating; do
    run_style "_translated" "$style" data/processed/mapped_en_ko_prelim_arthritis_translated.csv ko_to_en en_to_ko &
done; wait
echo "=== translated dataset finished ==="
