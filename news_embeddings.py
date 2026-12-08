"""
news_embeddings.py

A standalone, local version of what the Databricks notebook does with
Lakebase/pgvector -- fetch news, embed title+description, store vectors,
and search them by semantic similarity. No database, no cloud service:
just a JSON file on disk and cosine similarity computed with numpy.

Requires: pip install sentence-transformers numpy
"""

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from market_tools import fetch_raw_news
from tool_decorator import tool

STORE_PATH = Path("news_embeddings_store.json")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, small and fast

_model = None  # loaded lazily -- see get_model() below


@dataclass
class EmbeddedArticle:
    """One stored article + its vector. Mirrors the shape of the
    'embedding_text' row in the Databricks notebook, minus everything
    Postgres/pgvector-specific."""
    id: str
    ticker: str
    title: str
    published_utc: str
    embedding: list[float]


def get_model():
    """Load the sentence-transformers model once and reuse it.
    Lazy loading matters because initialization is slow (weights are
    downloaded and loaded), so it should happen at most once per run."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading {EMBEDDING_MODEL_NAME} (first call only)...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def load_store() -> list[EmbeddedArticle]:
    """Read the local JSON store into a list of EmbeddedArticle objects.
    Returns an empty list if the file doesn't exist yet."""
    if not STORE_PATH.exists():
        return []
    with open(STORE_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EmbeddedArticle(**item) for item in raw]


def save_store(articles: list[EmbeddedArticle]) -> None:
    """Write the full list back to disk as JSON, overwriting the file."""
    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(a) for a in articles], f, indent=2)


def embed_text(text: str) -> list[float]:
    """Compute the embedding for a single piece of text as a plain list of
    floats (numpy arrays can't be serialized to JSON directly)."""
    model = get_model()
    embedding = model.encode(text)
    return embedding.tolist()



def ingest_ticker_news(ticker: str, limit: int = 10) -> int:
    """
    Fetch raw news for a ticker, embed each new article's title+description,
    and add it to the store. Skips articles already present (by id).
    """
    existing = load_store()
    existing_ids = {article.id for article in existing}  # set, not a generator -- reusable across every check
    raw_articles = fetch_raw_news(ticker, limit)
 
    added_count = 0
    for article in raw_articles:
        article_id = article.get("id")
        if article_id not in existing_ids:
            text_to_embed = f"{article.get('title', '')}. {article.get('description', '')}"
            embedding = embed_text(text_to_embed)
            new_article = EmbeddedArticle(
                id=article_id,
                ticker=ticker,
                title=article.get("title", ""),
                published_utc=article.get("published_utc", ""),
                embedding=embedding,
            )
            existing.append(new_article)
            added_count += 1
 
    save_store(existing)
    return added_count


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors: dot(a, b) / (norm(a) * norm(b)).

    Returns a float between -1 and 1 (1 = same direction, 0 = unrelated,
    -1 = opposite). Zero vectors are treated as unrelated.
    """
    a_array = np.array(a)
    b_array = np.array(b)
    dot_product = np.dot(a_array, b_array)
    norm_a = np.linalg.norm(a_array)
    norm_b = np.linalg.norm(b_array)

    if norm_a == 0 or norm_b == 0:
        return 0.0  # avoid division by zero

    similarity = dot_product / (norm_a * norm_b)
    return similarity


def search_similar_news(query: str, top_k: int = 3) -> list[tuple[EmbeddedArticle, float]]:
    """Embed a natural-language query (e.g. "AI chip shortage concerns")
    and return the top_k stored articles ranked by cosine similarity, as
    (EmbeddedArticle, similarity_score) tuples, highest first.
    """
    query_embedding = embed_text(query)
    articles = load_store()

    # Compute similarity scores
    scored_articles = [
        (article, cosine_similarity(query_embedding, article.embedding))
        for article in articles
    ]

    # Sort by similarity score in descending order
    scored_articles.sort(key=lambda x: x[1], reverse=True)

    # Return the top_k results
    return scored_articles[:top_k]


@tool(name="search_news_history")
def search_news_history_tool(query: str, top_k: int = 3) -> str:
    """Search previously ingested news articles by meaning, not keywords.
    Use this to find past coverage related to a topic or theme, across
    any ticker that's been ingested. Returns the most semantically
    similar articles found, with their relevance scores."""
    try:
        results = search_similar_news(query, top_k=top_k)
    except Exception as e:
        return f"Error searching news history: {e}"
 
    if not results:
        return "No articles found in the store."
 
    lines = []
    for article, score in results:
        lines.append(
            f"[{score:.3f}] {article.ticker}: {article.title} ({article.published_utc})"
        )
    return "\n".join(lines)
 
 
if __name__ == "__main__":
    print("Ingesting news for NET and ORCL...")
    added_net = ingest_ticker_news("NET", limit=5)
    added_orcl = ingest_ticker_news("ORCL", limit=5)
    print(f"Added {added_net} NET articles, {added_orcl} ORCL articles")
 
    print("\nSearching for something semantically related...")
    results = search_similar_news("interest rates and inflation impact on tech stocks", top_k=3)
    for article, score in results:
        print(f"  [{score:.3f}] {article.ticker}: {article.title}")


    