# cross_cultural

## Project layout
- `src/` — library / core Python code
- `scripts/` — runnable entry-point scripts
- `prompts/` — prompt templates
- `data/` — datasets (`data/raw/` holds original data)
- `outputs/` — generated results (git-ignored)

## Rules

### Running Python
- Always run Python inside the `default` Docker image, never on the host:
  ```bash
  docker run --rm --gpus all --env-file ~/.env \
    -v /media/volume:/media/volume \
    -w /media/volume/cross_cultural \
    default python ...
  ```
- Never `pip install` on the host. If a package is missing, ask the user instead of installing it on the host.

### Data
- `data/raw/` is read-only. Do not modify, overwrite, move, or delete anything in it.
  Write derived/processed data elsewhere (e.g. `data/processed/` or `outputs/`).

### Secrets
- Never print, echo, log, or display API keys or the contents of `.env` / `~/.env`.
- Never commit API keys or `.env` files. Check staged changes for secrets before committing.
