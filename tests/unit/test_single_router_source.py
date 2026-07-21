from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import (
    DeepSeekRouter,
    create_deepseek_router,
    create_routed_executor,
)


def test_single_router_source(routing_settings) -> None:
    router = create_deepseek_router(routing_settings)
    executor = create_routed_executor(
        routing_settings,
        provider=MockLLMClient(),
    )
    assert isinstance(router, DeepSeekRouter)
    assert isinstance(executor.router, DeepSeekRouter)
    assert router.policy == executor.router.policy
