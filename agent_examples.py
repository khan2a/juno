import asyncio
import logging
import os
from collections.abc import Sequence
from time import perf_counter
from typing import Literal

from datasets import load_dataset
from dotenv import load_dotenv
from pydantic import BaseModel

from juno.agent import Agent
from juno.llm import LlmClient
from juno.tools.base import BaseTool
from juno.tools.mcp import load_mcp_tools
from juno.tools.search import WebSearchTool
from juno.utils import display_trace

load_dotenv(override=True)

logger = logging.getLogger(__name__)

GAIA_INSTRUCTIONS = """You are a general AI assistant. I will ask you a question.
First, determine if you can solve this problem with your current capabilities and set "is_solvable" accordingly.
If you can solve it, set "is_solvable" to true and provide your answer in "final_answer".
If you cannot solve it, set "is_solvable" to false and explain why in "unsolvable_reason".
Your final answer should be a number OR as few words as possible OR a comma-separated list of numbers and/or strings.
If you are asked for a number, don't use a comma to write the number or units unless specified otherwise.
If you are asked for a string, don't use articles or abbreviations.
If you are asked for a comma-separated list, apply the above rules.
Let's think step by step."""


async def get_mcp_tools():
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is not set in the environment variables.")

    return await load_mcp_tools(
        {
            "command": "npx",
            "args": ["-y", "tavily-mcp@latest"],
            "env": {**os.environ, "TAVILY_API_KEY": api_key},
        }
    )


class SentimentAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    key_phrases: list[str]


class GaiaOutput(BaseModel):
    is_solvable: bool
    unsolvable_reason: str = ""
    final_answer: str = ""


def create_agent(
    name: str,
    tools: list[BaseTool] | None = None,
    instructions: str = "Use the available tools to complete the user's request.",
    output_type: type[BaseModel] | None = None,
    model: str = "gpt-5.4-nano",
) -> Agent:
    """Create a named agent using shared defaults."""
    return Agent(
        name=name,
        model=LlmClient(model=model),
        tools=tools or [],
        instructions=instructions,
        output_type=output_type,
    )


async def run_agent(
    agent: Agent,
    query: str,
    *,
    timeout: float = 120,
    semaphore: asyncio.Semaphore | None = None,
):
    """Run an agent with isolated context, timeout, and structured logging."""

    async def execute():
        started_at = perf_counter()
        logger.info("agent_started agent=%s query=%r", agent.name, query)
        try:
            result = await agent.run(query)
        except Exception:
            logger.exception("agent_failed agent=%s", agent.name)
            raise

        logger.info(
            "agent_completed agent=%s steps=%d duration_seconds=%.3f",
            agent.name,
            result.context.current_step,
            perf_counter() - started_at,
        )
        return result

    async def run():
        if semaphore is None:
            return await asyncio.wait_for(execute(), timeout=timeout)
        async with semaphore:
            return await asyncio.wait_for(execute(), timeout=timeout)

    try:
        return await run()
    except TimeoutError:
        logger.error("agent_timed_out agent=%s timeout_seconds=%s", agent.name, timeout)
        raise


async def run_agents_parallel(
    runs: Sequence[tuple[Agent, str]],
    *,
    max_concurrency: int = 3,
    timeout: float = 120,
):
    """Run independent agent jobs concurrently without sharing context."""
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")

    semaphore = asyncio.Semaphore(max_concurrency)
    results = await asyncio.gather(
        *(
            run_agent(agent, query, timeout=timeout, semaphore=semaphore)
            for agent, query in runs
        ),
        return_exceptions=True,
    )

    cancellations = [
        result for result in results if isinstance(result, asyncio.CancelledError)
    ]
    if cancellations:
        raise cancellations[0]

    failures = [result for result in results if isinstance(result, Exception)]
    if failures:
        raise ExceptionGroup("Parallel agent execution failed", failures)
    return results


async def run_sentiment_analysis_agent(query: str):
    agent = create_agent(
        "sentiment_analysis",
        instructions="Analyze the sentiment of the provided text.",
        output_type=SentimentAnalysis,
    )
    return await run_agent(agent, query)


async def run_web_search_agent(query: str):
    agent = create_agent(
        "web_search",
        tools=[WebSearchTool()],
        instructions="Perform a web search for the provided query.",
    )
    return await run_agent(agent, query)


def is_correct(prediction: str | None, answer: str) -> bool:
    """Compare a GAIA prediction using the benchmark's normalized format."""
    if prediction is None:
        return False
    return prediction.strip().casefold() == answer.strip().casefold()


async def run_gaia_agent():
    dataset = load_dataset(
        "gaia-benchmark/GAIA",
        "2023_level1",
        split="validation",
    ).select(range(3))

    mcp_tools = await get_mcp_tools()
    gaia_agent = create_agent(
        name="gaia",
        tools=mcp_tools,
        instructions=GAIA_INSTRUCTIONS,
        output_type=GaiaOutput,
    )
    problems = list(dataset)
    results = await run_agents_parallel(
        [(gaia_agent, problem["Question"]) for problem in problems]
    )

    correct_count = 0
    for problem, result in zip(problems, results, strict=True):
        output = result.output
        correct = is_correct(output.final_answer, problem["Final answer"])
        correct_count += int(correct)

        print(f"\nTask: {problem['task_id']}")
        print(f"Expected: {problem['Final answer']}")
        print(f"Answer: {output.final_answer}")
        print(f"Correct: {correct}")
        print(f"Steps: {result.context.current_step}")
        display_trace(result.context)

    print(f"\nScore: {correct_count}/{len(problems)}")


async def main():
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # await run_sentiment_analysis_agent(
    #     "This product exceeded my expectations! Highly recommend."
    # )
    # await run_web_search_agent("Latest news on AI advancements")
    await run_gaia_agent()


if __name__ == "__main__":
    asyncio.run(main())
