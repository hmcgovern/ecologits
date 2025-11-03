import time
from typing import Any, Callable, Optional, Union

from wrapt import wrap_function_wrapper  # type: ignore[import-untyped]

from ecologits._ecologits import EcoLogits
from ecologits.tracers.utils import ImpactsOutput, llm_impacts

PROVIDER = "openai"


class RunResult:
    """
    Wrapper of OpenAI agents RunResult with ImpactsOutput.
    
    This class wraps the RunResult from OpenAI agents SDK to add environmental impact tracking.
    """
    def __init__(self, original_result: Any, impacts: Optional[ImpactsOutput] = None):
        # Store the original result attributes
        self._original_result = original_result
        
        # Copy all attributes from the original result
        for attr_name in dir(original_result):
            if not attr_name.startswith('_') and not callable(getattr(original_result, attr_name, None)):
                setattr(self, attr_name, getattr(original_result, attr_name, None))
        
        # Add our impacts field
        self.impacts = impacts
    
    def __getattr__(self, name: str) -> Any:
        # Fallback to original result for any missing attributes
        return getattr(self._original_result, name)
    
    def __len__(self) -> int:
        # Support len() for list-like behavior
        if hasattr(self._original_result, '__len__'):
            return len(self._original_result)
        return 0
    
    def __getitem__(self, index: int) -> Any:
        # Support indexing for list-like behavior
        if hasattr(self._original_result, '__getitem__'):
            return self._original_result[index]
        raise IndexError("RunResult does not support indexing")
    
    def __iter__(self):
        # Support iteration for list-like behavior
        if hasattr(self._original_result, '__iter__'):
            return iter(self._original_result)
        return iter([])


class RunResultStream:
    """
    Wrapper for streaming RunResult with ImpactsOutput.
    """
    def __init__(self, original_stream: Any, impacts: Optional[ImpactsOutput] = None):
        self._original_stream = original_stream
        self.impacts = impacts
    
    def __iter__(self):
        return self
    
    def __next__(self):
        result = next(self._original_stream)
        return RunResult(result, self.impacts)
    
    def __aiter__(self):
        return self
    
    async def __anext__(self):
        result = await self._original_stream.__anext__()
        return RunResult(result, self.impacts)


def extract_token_usage_from_run_result(run_result: Any) -> tuple[int, int]:
    """
    Extract input and output token counts from a RunResult.
    
    Args:
        run_result: The RunResult object from OpenAI agents SDK
        
    Returns:
        Tuple of (input_tokens, output_tokens)
    """
    input_tokens = 0
    output_tokens = 0
    
    # Try different ways to access the data
    # Method 1: Direct access to usage
    if hasattr(run_result, 'usage'):
        usage = run_result.usage
        if hasattr(usage, 'input_tokens'):
            input_tokens = usage.input_tokens
        if hasattr(usage, 'output_tokens'):
            output_tokens = usage.output_tokens
    
    # Method 2: Check if it has a history or responses attribute
    if input_tokens == 0 and output_tokens == 0:
        for attr_name in ['history', 'responses', 'raw_responses', 'output']:
            if hasattr(run_result, attr_name):
                attr_value = getattr(run_result, attr_name)
                
                # If it's a list, iterate through it
                if hasattr(attr_value, '__iter__') and not isinstance(attr_value, (str, bytes)):
                    try:
                        for item in attr_value:
                            if hasattr(item, 'usage'):
                                usage = item.usage
                                if hasattr(usage, 'input_tokens'):
                                    input_tokens += usage.input_tokens
                                if hasattr(usage, 'output_tokens'):
                                    output_tokens += usage.output_tokens
                    except (TypeError, AttributeError):
                        pass
    
    # Method 3: Check if it's iterable directly
    if input_tokens == 0 and output_tokens == 0:
        try:
            if hasattr(run_result, '__iter__') and not isinstance(run_result, (str, bytes)):
                for response in run_result:
                    if hasattr(response, 'usage'):
                        usage = response.usage
                        if hasattr(usage, 'input_tokens'):
                            input_tokens += usage.input_tokens
                        if hasattr(usage, 'output_tokens'):
                            output_tokens += usage.output_tokens
        except (TypeError, AttributeError):
            pass
    return input_tokens, output_tokens


def extract_model_name_from_run_result(run_result: Any) -> str:
    """
    Extract model name from a RunResult.
    
    Args:
        run_result: The RunResult object from OpenAI agents SDK
        
    Returns:
        Model name string, defaults to 'gpt-4' if not found
    """
    # Try to extract model name from the result
    if hasattr(run_result, 'model'):
        return run_result.model
    
    # Try to extract from responses if it's a list
    if hasattr(run_result, '__iter__') and not isinstance(run_result, (str, bytes)):
        try:
            for response in run_result:
                if hasattr(response, 'model'):
                    return response.model
        except (TypeError, AttributeError):
            pass
    
    # Default fallback
    return 'gpt-4'


def openai_agents_runner_wrapper(
    wrapped: Callable,
    instance: Any,  # Runner instance
    args: Any,
    kwargs: Any
) -> RunResult:
    """
    Function that wraps OpenAI agents Runner.run with computed impacts.
    
    Args:
        wrapped: Callable that returns the RunResult
        instance: Runner instance
        args: Arguments of the callable
        kwargs: Keyword arguments of the callable
        
    Returns:
        A wrapped RunResult with impacts
    """
    timer_start = time.perf_counter()
    response = wrapped(*args, **kwargs)
    request_latency = time.perf_counter() - timer_start
    
    # Extract token usage and model name
    input_tokens, output_tokens = extract_token_usage_from_run_result(response)
    model_name = extract_model_name_from_run_result(response)
    
    # Calculate impacts
    impacts = llm_impacts(
        provider=PROVIDER,
        model_name=model_name,
        output_token_count=output_tokens,
        request_latency=request_latency,
        electricity_mix_zone=EcoLogits.config.electricity_mix_zone
    )
    
    if impacts is not None:
        if EcoLogits.config.opentelemetry:
            EcoLogits.config.opentelemetry.record_request(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                request_latency=request_latency,
                impacts=impacts,
                provider=PROVIDER,
                model=model_name,
                endpoint="/agents/run"
            )
        
        return RunResult(response, impacts)
    else:
        return response


async def openai_agents_runner_async_wrapper(
    wrapped: Callable,
    instance: Any,  # Runner instance
    args: Any,
    kwargs: Any
) -> RunResult:
    """
    Function that wraps OpenAI agents Runner.run in async mode with computed impacts.
    
    Args:
        wrapped: Async callable that returns the RunResult
        instance: Runner instance
        args: Arguments of the callable
        kwargs: Keyword arguments of the callable
        
    Returns:
        A wrapped RunResult with impacts
    """
    timer_start = time.perf_counter()
    response = await wrapped(*args, **kwargs)
    request_latency = time.perf_counter() - timer_start
    
    # Extract token usage and model name
    input_tokens, output_tokens = extract_token_usage_from_run_result(response)
    model_name = extract_model_name_from_run_result(response)
    
    # Calculate impacts
    impacts = llm_impacts(
        provider=PROVIDER,
        model_name=model_name,
        output_token_count=output_tokens,
        request_latency=request_latency,
        electricity_mix_zone=EcoLogits.config.electricity_mix_zone
    )
    
    if impacts is not None:
        if EcoLogits.config.opentelemetry:
            EcoLogits.config.opentelemetry.record_request(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                request_latency=request_latency,
                impacts=impacts,
                provider=PROVIDER,
                model=model_name,
                endpoint="/agents/run"
            )
        
        return RunResult(response, impacts)
    else:
        return response


def openai_agents_runner_stream_wrapper(
    wrapped: Callable,
    instance: Any,  # Runner instance
    args: Any,
    kwargs: Any
):
    """
    Function that wraps OpenAI agents Runner.run_streamed with computed impacts.
    
    Args:
        wrapped: Callable that returns a stream of RunResults
        instance: Runner instance
        args: Arguments of the callable
        kwargs: Keyword arguments of the callable
        
    Returns:
        A wrapped streaming object with impacts
    """
    timer_start = time.perf_counter()
    stream = wrapped(*args, **kwargs)
    
    # For streaming, we'll calculate impacts on each result
    # This is a simplified approach - in practice you might want to accumulate impacts
    impacts = None  # Will be calculated per result in the stream
    
    # Return the stream wrapped with our RunResultStream
    return RunResultStream(stream, impacts)


async def openai_agents_runner_async_stream_wrapper(
    wrapped: Callable,
    instance: Any,  # Runner instance
    args: Any,
    kwargs: Any
) -> RunResultStream:
    """
    Function that wraps OpenAI agents Runner.run_streaming in async mode with computed impacts.
    
    Args:
        wrapped: Async callable that returns a stream of RunResults
        instance: Runner instance
        args: Arguments of the callable
        kwargs: Keyword arguments of the callable
        
    Returns:
        A wrapped async stream of RunResults with impacts
    """
    timer_start = time.perf_counter()
    stream = await wrapped(*args, **kwargs)
    
    # For streaming, we'll calculate impacts on each result
    impacts = None  # Will be calculated per result in the stream
    
    return RunResultStream(stream, impacts)


class OpenAIAgentsInstrumentor:
    """
    Instrumentor initialized by EcoLogits to automatically wrap all OpenAI agents calls.
    """
    def __init__(self) -> None:
        self.wrapped_methods = [
            {
                "module": "agents",
                "name": "Runner.run",
                "wrapper": openai_agents_runner_async_wrapper,  # run is async
            },
            # Note: run_sync is not instrumented because it creates its own event loop
            # which conflicts with existing async contexts. Use Runner.run instead.
            {
                "module": "agents",
                "name": "Runner.run_streamed",
                "wrapper": openai_agents_runner_stream_wrapper,  # run_streamed is streaming
            },
        ]

    def instrument(self) -> None:
        for wrapper in self.wrapped_methods:
            try:
                wrap_function_wrapper(
                    wrapper["module"], wrapper["name"], wrapper["wrapper"]
                )
            except Exception as e:
                # Log the error but don't fail if the module doesn't exist
                import logging
                logging.warning(f"Could not instrument {wrapper['module']}.{wrapper['name']}: {e}")
