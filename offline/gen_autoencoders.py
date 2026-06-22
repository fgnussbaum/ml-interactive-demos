"""Generate site/data/autoencoders.json.

Trains 11 Fashion-MNIST MLP autoencoders (or loads from cache in
offline/models/autoencoder/) and writes the full payload for the interactive demo.

Run when the recipe changes:

    .venv/Scripts/python offline/gen_autoencoder.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.autoencoder import build_payload

OUT = Path(__file__).parent.parent / "site" / "data" / "autoencoders.json"


def main() -> None:
    payload = build_payload()
    OUT.write_text(json.dumps(payload))
    print(f"\nwrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
