from backend.domain.audit_schemas import CompactProcedureBranchResult
from backend.services.literature.procedure_branch_v12 import (
    COMPACT_PROCEDURE_FIELDS,
    compact_output_reduction_ratio,
)


def test_procedure_branch_compact_output() -> None:
    assert set(CompactProcedureBranchResult.model_fields) == (
        COMPACT_PROCEDURE_FIELDS
    )
    assert compact_output_reduction_ratio() >= 0.5
    assert "reasoning" not in COMPACT_PROCEDURE_FIELDS
    assert "evidence_packet" not in COMPACT_PROCEDURE_FIELDS
