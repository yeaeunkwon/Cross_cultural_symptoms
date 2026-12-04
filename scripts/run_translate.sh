#!/usr/bin/env bash
# Literal EN<->KO translation of the symptom expressions, inside the `default` Docker image.
# Usage: scripts/run_translate.sh [--input PATH] [--limit N] [--output PATH]
set -euo pipefail

ENV_FILE="${ENV_FILE:-$HOME/.env}"
if [[ ! -f "$ENV_FILE" ]]; then
    echo "Env file not found: $ENV_FILE" >&2
    exit 1
fi

docker run --rm --gpus all --env-file "$ENV_FILE" \
    -v /media/volume:/media/volume \
    -w /media/volume/cross_cultural \
    default python scripts/translate.py "$@"
