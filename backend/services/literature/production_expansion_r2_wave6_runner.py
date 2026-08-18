"""Execute the approved Production Expansion R2 Stage 2 wave 6."""

from __future__ import annotations

import json

from backend.services.literature.production_expansion_r2_wave2_runner import run

if __name__ == "__main__":
    print(json.dumps(run(wave=6), ensure_ascii=False, indent=2))
