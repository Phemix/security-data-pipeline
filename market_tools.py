"""
market_tools.py

Real tools hitting the actual Massive.com REST API (formerly Polygon.io).
"""

import os
import requests

from tool_decorator import tool

MASSIVE_API_KEY = os.environ.get("MASSIVE_API_KEY")
BASE_URL = "https://api.massive.com"


@tool(name="get_stock_snapshot")
def get_stock_snapshot(ticker: str) -> str:
    """Get the previous trading day's open/high/low/close and volume
    for a stock ticker (end-of-day data, free-tier compatible)."""
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker.upper()}/prev"
    try:
        response = requests.get(url, params={"apiKey": MASSIVE_API_KEY}, timeout=10)
        response.raise_for_status()
        data = response.json()

        results = data.get("results", [])
        if not results:
            return f"No data available for '{ticker}'."

        bar = results[0]
        return (
            f"{ticker.upper()} previous day: "
            f"open={bar.get('o', 'n/a')}, "
            f"high={bar.get('h', 'n/a')}, "
            f"low={bar.get('l', 'n/a')}, "
            f"close={bar.get('c', 'n/a')}, "
            f"volume={bar.get('v', 'n/a')}."
        )
    except requests.exceptions.HTTPError as e:
        return f"Error fetching data for '{ticker}': {e}"
    except requests.exceptions.RequestException as e:
        return f"Network error fetching data for '{ticker}': {e}"


def fetch_raw_news(ticker: str, limit: int = 3) -> list[dict]:
    """Fetch raw article dicts from Massive's news endpoint -- the
    structured data (title, description, published_utc, etc.), before
    any formatting for the model. Shared by the get_ticker_news tool
    AND the embeddings pipeline, so the actual API call only lives in
    one place."""
    try:
        url = f"{BASE_URL}/v2/reference/news"
        response = requests.get(
            url,
            params={"ticker": ticker.upper(), "limit": limit, "apiKey": MASSIVE_API_KEY},
            timeout=10,
        )
        response.raise_for_status()
        return response.json().get("results", [])

    except requests.exceptions.HTTPError as e:
        return f"Error fetching raw news '{ticker}': {e}"
    except requests.exceptions.RequestException as e:
        return f"Network error fetching raw news  '{ticker}': {e}"


@tool(name="get_ticker_news")
def get_ticker_news(ticker: str, limit: int = 3) -> str:
    """Get recent news articles related to a stock ticker."""
    try:
        results = fetch_raw_news(ticker, limit)

        if not results:
            return f"No news found for '{ticker}'."

        articles = []
        for item in results:
            title = item.get("title", "No title")
            publisher = item.get("publisher", {}).get("name", "Unknown publisher")
            published_utc = item.get("published_utc", "Unknown date")
            articles.append(f"{title} (by {publisher}, published {published_utc})")

        return "\n".join(articles)

    except requests.exceptions.HTTPError as e:
        return f"Error fetching news for '{ticker}': {e}"
    except requests.exceptions.RequestException as e:
        return f"Network error fetching news for '{ticker}': {e}"


if __name__ == "__main__":
    print(get_ticker_news("ORCL", limit=3))