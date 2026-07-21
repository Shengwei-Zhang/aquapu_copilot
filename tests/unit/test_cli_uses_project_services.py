from pathlib import Path


def test_cli_uses_project_services() -> None:
    source = Path("backend/cli.py").read_text(encoding="utf-8")
    assert "PilotReportingService" in source
    assert "RouteValidationService" in source
    assert "ArtifactManifestService" in source
    assert "resolve_route(" not in source
    assert "load_workbook(" not in source
