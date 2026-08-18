import pytest

from backend.domain.single_document_pipeline import PipelineMode
from backend.services.literature.single_document_pipeline import (
    RealAPIGateError,
)


def test_single_document_real_api_requires_every_gate(
    single_document_workspace,
) -> None:
    _, _, document_id, service = single_document_workspace

    with pytest.raises(RealAPIGateError):
        service.run(
            document_id=document_id,
            mode=PipelineMode.REAL,
            allow_real_api=True,
        )
