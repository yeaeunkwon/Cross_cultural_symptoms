#!/usr/bin/env bash
# Parse structured / structured_v2 / rating outputs into comparison tables (outputs/extracted/).
set -euo pipefail
docker run --rm \
    -v /media/volume:/media/volume \
    -w /media/volume/cross_cultural \
    default python scripts/extract_responses.py "$@"
