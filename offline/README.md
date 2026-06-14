# offline/

Python tooling that produces the committed JSON assets in `site/data/` — run by hand when a recipe changes, never deployed.

| Entry | Purpose |
|-------|---------|
| `compute/` | Shared offline compute libs reused by generators |
| `game/` | Classification-game engine and config (source for `gen_classification_game.py`) |
| `explore/` | Sandbox scripts for prototyping new demos |
| `gen_<demo>.py` | One generator per demo; writes `site/data/<demo>.json` |
| `regenerate_all.py` | Runs all generators in sequence |

Run any generator with the local venv: `.venv/Scripts/python.exe offline/gen_<demo>.py`
