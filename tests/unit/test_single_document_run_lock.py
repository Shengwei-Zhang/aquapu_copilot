import json
import os
from datetime import UTC, datetime

import pytest

from backend.services.literature.single_document_pipeline import (
    RunAlreadyActiveError,
    RunLock,
)


def test_single_document_run_lock_blocks_live_process_and_recovers_stale(
    tmp_path,
) -> None:
    path = tmp_path / "run.lock"
    with RunLock(path, "run-1"), pytest.raises(RunAlreadyActiveError), RunLock(path, "run-2"):
        pass
    path.write_text(
        json.dumps(
            {
                "run_id": "stale",
                "pid": os.getpid() + 10_000_000,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
    )

    with RunLock(path, "run-3"):
        assert path.exists()
    assert not path.exists()
