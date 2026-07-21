from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_correction_v2 import _registries


def test_provenance_foreign_keys_are_not_orphaned(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    for package in v2_packages.values():
        entity_ids = set().union(*_registries(package).values())
        assert all(provenance.entity_id in entity_ids for provenance in package.provenance)
