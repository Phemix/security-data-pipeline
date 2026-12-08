"""
news_embeddings_pg.py

Postgres + pgvector (Databricks Lakebase) storage layer for news embeddings.
Provides the same functions as news_embeddings.py, with the JSON-file
load/save replaced by SQL, so ingestion, similarity search, and the @tool
wrapper behave the same way.

Local Postgres setup (for development without Lakebase):
    sudo apt install postgresql postgresql-16-pgvector
    sudo -u postgres psql -c "CREATE USER stockagent WITH PASSWORD '<password>' SUPERUSER;"
    sudo -u postgres psql -c "CREATE DATABASE stockagent OWNER stockagent;"
    sudo -u postgres psql -d stockagent -c "CREATE EXTENSION vector;"

Requires: pip install psycopg2-binary
"""

import psycopg2
from psycopg2.extras import execute_values
from databricks.sdk import WorkspaceClient

from market_tools import fetch_raw_news
from news_embeddings import embed_text  # reuse the same embedding function
from tool_decorator import tool

# --- Lakebase Autoscaling connection ---
# This project uses the newer projects/branches/endpoints resource model
# (see `databricks postgres list-projects/list-branches/
# list-endpoints`), not the older flat "database instance" model --
# hence w.postgres.*, not w.database.*.

PROJECT_ID = "phemix-lakebase-ticker-project"
BRANCH_ID = "production"
ENDPOINT_ID = "primary"
ENDPOINT_PATH = f"projects/{PROJECT_ID}/branches/{BRANCH_ID}/endpoints/{ENDPOINT_ID}"
PG_HOST = "ep-gentle-heart-d86w0n34.database.us-east-2.cloud.databricks.com"  # direct host:
                                                                                # the pooler host
                                                                                # silently fails
                                                                                # OAuth/SASL auth,
                                                                                # verified in testing


def get_connection():
    w = WorkspaceClient(profile="phemix-ticker")  # Databricks CLI profile from `databricks auth login`
    cred = w.postgres.generate_database_credential(endpoint=ENDPOINT_PATH)
    return psycopg2.connect(
        host=PG_HOST,
        dbname="databricks_postgres",
        user="femi.oyinkansola1@gmail.com",
        password=cred.token,
        sslmode="require",
        port=5432,
    )


def init_schema():
    """Create the table + vector index if they don't exist yet.
    Equivalent to nothing in the JSON version -- files don't need
    a schema declared up front, tables do."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS news_articles (
                    id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    title TEXT NOT NULL,
                    published_utc TEXT,
                    embedding vector(384) NOT NULL,
                    PRIMARY KEY (id, ticker)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS news_articles_embedding_idx
                ON news_articles USING lakebase_ann (embedding vector_cosine_ops);
            """)
        conn.commit()


def ingest_ticker_news(ticker: str, limit: int = 10) -> int:
    """Same logic as the JSON version's ingest_ticker_news, but the
    per-ticker dedup is now a real PRIMARY KEY constraint (id, ticker)
    instead of a Python set -- the DATABASE enforces uniqueness now,
    not application code."""
    raw_articles = fetch_raw_news(ticker, limit)

    added_count = 0
    with get_connection() as conn:
        with conn.cursor() as cur:
            for article in raw_articles:
                article_id = article.get("id")
                title = article.get("title", "")
                description = article.get("description", "")
                published_utc = article.get("published_utc", "")
                embedding = embed_text(f"{title}. {description}")

                # ON CONFLICT DO NOTHING: deduplication is enforced
                # by the database, equivalent to the JSON version's
                # id check.
                cur.execute(
                    """
                    INSERT INTO news_articles (id, ticker, title, published_utc, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (id, ticker) DO NOTHING
                    """,
                    (article_id, ticker, title, published_utc, embedding),
                )
                if cur.rowcount > 0:
                    added_count += 1
        conn.commit()

    return added_count


def search_similar_news(query: str, top_k: int = 3) -> list[dict]:
    """Same job as the JSON version's search_similar_news, but the
    cosine similarity computation and the sorting BOTH happen inside
    Postgres now, using the index -- not a Python loop over every
    row in memory."""
    query_embedding = embed_text(query)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, title, published_utc,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM news_articles
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, query_embedding, top_k),
            )
            rows = cur.fetchall()

    return [
        {"ticker": r[0], "title": r[1], "published_utc": r[2], "similarity": r[3]}
        for r in rows
    ]


@tool(name="search_news_history_pg")
def search_news_history_tool(query: str, top_k: int = 3) -> str:
    """Search previously ingested news articles by meaning (Postgres-backed
    version). Same behavior as search_news_history, backed by a real
    database instead of a local file."""
    try:
        results = search_similar_news(query, top_k=top_k)
    except Exception as e:
        return f"Error searching news history: {e}"

    if not results:
        return "No articles found in the store."

    return "\n".join(
        f"[{r['similarity']:.3f}] {r['ticker']}: {r['title']} ({r['published_utc']})"
        for r in results
    )