"""Plan output-feasible Production Expansion R2 Stage 2 wave 5 revision 1."""

from __future__ import annotations

import json

from backend.services.literature.production_expansion_r2_wave3_planner import (
    build,
)

if __name__ == "__main__":
    print(
        json.dumps(
            build(wave=5, revision="revision1"),
            ensure_ascii=False,
            indent=2,
        )
    )
