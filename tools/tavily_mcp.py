import os

from dotenv import load_dotenv
from fastmcp import FastMCP
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

mcp = FastMCP("custom-tavily-search")


@mcp.tool("tavily_search", description="Search the web using Tavily")
def search_web(query: str, max_results: int = 5) -> str:
    """Search the web using Tavily API.

    Args:
        query (str): The search query.
        max_results (int, optional): Maximum number of results to return. Defaults to 5.

    Returns:
        str: The search results as a string.
    """
    try:
        response = tavily_client.search(query=query, max_results=max_results)
        results = response.get("results", [])
        return "\n".join(
            f"{index}. {result.get('title', 'Untitled')}: {result.get('url', '')}"
            for index, result in enumerate(results, start=1)
        )
    except Exception as e:  # noqa: BLE001 - SDK failures are returned as tool output
        return f"An error occurred while searching: {e!s}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
