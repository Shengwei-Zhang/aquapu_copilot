import subprocess
import sys


def test_deepseek_v31_routing_dry_run() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_deepseek_routes_v31.py",
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('"success": true') == 7
    assert '"actual_route": "pro/high"' in result.stdout
    assert '"actual_route": "pro/max"' in result.stdout
