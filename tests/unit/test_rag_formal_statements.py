"""Formal R&D Assistant evidence statements expose the complete reviewed record."""

from backend.domain.formal_literature import FormalLiteratureEntity
from backend.services.rag_service import _formal_entity_statement


def test_formal_test_method_statement_includes_documented_conditions() -> None:
    entity = FormalLiteratureEntity(
        entity_id="TM-1",
        entity_type="test_method",
        document_id="PAT-1",
        payload={
            "property_name": "180° peel strength",
            "substrate_pair": ["PVC", "wood"],
            "conditioning_state": "as_prepared",
            "peel_angle": 180.0,
            "conditions": {"test_rate": "50 mm/min"},
        },
    )

    statement = _formal_entity_statement("EX1-ADHESIVE", entity)

    assert "substrates PVC / wood" in statement
    assert "conditioning as_prepared" in statement
    assert "angle 180.0°" in statement
    assert "test rate 50 mm/min" in statement


def test_formal_measurement_statement_names_its_test_method() -> None:
    entity = FormalLiteratureEntity(
        entity_id="MEAS-1",
        entity_type="measurement",
        document_id="PAT-1",
        test_method_id="TM-1",
        payload={
            "property_name": "180° peel strength",
            "raw_value": 4.5,
            "raw_unit": "N/mm",
        },
    )

    statement = _formal_entity_statement("EX1-ADHESIVE", entity)

    assert "180° peel strength = 4.5 N/mm" in statement
    assert "using TM-1" in statement
