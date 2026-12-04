#!/usr/bin/env bash
# Run the preliminary EN/KO experiment inside the `default` Docker image.
# Usage: scripts/run_prelim.sh [--limit N] [--output PATH]
# Extra arguments are forwarded to scripts/prelim.py.
set -euo pipefail

ENV_FILE="${ENV_FILE:-$HOME/.env}"
if [[ ! -f "$ENV_FILE" ]]; then
    echo "Env file not found: $ENV_FILE" >&2
    exit 1
fi

docker run --rm --gpus all --env-file "$ENV_FILE" \
    -v /media/volume:/media/volume \
    -w /media/volume/cross_cultural \
    default python scripts/prelim.py "$@"
