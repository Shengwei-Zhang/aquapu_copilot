import subprocess
import sys


def test_deepseek_gold_routing_dry_run() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_deepseek_routing_on_gold_tasks.py",
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('"success": true') == 6
