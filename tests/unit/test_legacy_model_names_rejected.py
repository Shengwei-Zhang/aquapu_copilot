import pytest

from backend.core.config import Settings
from backend.llm.routing.policies import load_routing_policy


@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-reasoner"])
def test_legacy_model_names_are_rejected(model: str) -> None:
    settings = Settings(
        _env_file=None,
        deepseek_flash_model=model,
        deepseek_routing_config="config/deepseek_routing.yaml",
    )
    with pytest.raises(ValueError, match="prohibited"):
        load_routing_policy(settings)
