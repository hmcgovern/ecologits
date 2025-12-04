import pytest
from agents import Agent, Runner


@pytest.fixture(scope="session")
def openai_agents_tracer_init():
    """Initialize EcoLogits with openai_agents provider for testing."""
    from ecologits import EcoLogits
    EcoLogits.init(providers=["openai_agents"])


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_agents_runner_run(openai_agents_tracer_init):
    """Test that Runner.run returns a RunResult with impacts attribute."""
    agent = Agent(
        name="test_agent",
        model="gpt-4o-mini",
        instructions="You are a helpful assistant. Respond briefly."
    )
    
    result = await Runner.run(agent, "Hello, say 'test' and nothing else.")
    
    # Verify the result has the impacts attribute
    assert hasattr(result, 'impacts'), "RunResult should have an impacts attribute"
    assert result.impacts is not None, "impacts should not be None"
    assert result.impacts.energy.value > 0, "energy value should be greater than 0"
    assert result.impacts.gwp.value > 0, "gwp value should be greater than 0"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_agents_runner_run_streamed(openai_agents_tracer_init):
    """Test that Runner.run_streamed returns results with impacts attribute."""
    agent = Agent(
        name="test_agent",
        model="gpt-4o-mini",
        instructions="You are a helpful assistant. Respond briefly."
    )
    
    # Test streaming - check that results have impacts attribute
    result_count = 0
    async for result in Runner.run_streamed(agent, "Hello, say 'test' and nothing else."):
        result_count += 1
        # Verify the result has the impacts attribute (this is the main requirement)
        assert hasattr(result, 'impacts'), "Streamed RunResult should have an impacts attribute"
        # Note: impacts may be None for streaming results depending on implementation
        # but the attribute should always exist
        # Just check first few results to avoid long tests
        if result_count >= 3:
            break
    
    assert result_count > 0, "Should receive at least one streamed result"

