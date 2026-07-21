"""Load and finalize only the two allow-listed v3.1 pilot packages."""

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_finalization_v311 import (
    finalize_package_v311,
)
from backend.services.literature.unified_preprocessing import PILOT_DOCUMENTS


def run_pilot_finalization_v311(
    settings: Settings,
) -> list[DocumentPackage]:
    packages: list[DocumentPackage] = []
    for document_id in PILOT_DOCUMENTS:
        output_dir = settings.unified_interim_dir / document_id
        source = output_dir / "final_package_v31.json"
        package = DocumentPackage.model_validate_json(
            source.read_text(encoding="utf-8")
        )
        package = finalize_package_v311(package)
        (output_dir / "final_package_v311.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
        packages.append(package)
    return packages
