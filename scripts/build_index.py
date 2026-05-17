"""
Build the FAISS index from the SHL product catalog.

Run this script once (or during Docker build / Render build step) to
pre-compute embeddings and persist the FAISS index to disk. This way,
the server starts up fast without needing to re-embed at every cold start.

Usage:
    python scripts/build_index.py
"""

import logging
import sys
import time
from pathlib import Path

# Add project root to path so we can import app modules
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.catalog import load_catalog
from app.retriever import CatalogRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Build and persist the FAISS index."""
    start = time.time()

    logger.info("Loading catalog...")
    catalog = load_catalog()
    logger.info("Loaded %d assessments", len(catalog.assessments))

    # Log catalog statistics
    logger.info("Unique categories: %s", catalog.unique_keys)
    logger.info("Unique job levels: %s", catalog.unique_job_levels)

    logger.info("Building FAISS index (this may take a minute on first run)...")
    # The CatalogRetriever constructor will build and save the index
    retriever = CatalogRetriever(catalog)

    # Verify with a test search
    test_queries = [
        "Java developer mid-level",
        "personality assessment for managers",
        "cognitive ability test entry level",
        "Python programming test",
        "leadership assessment for executives",
    ]

    logger.info("\n--- Test Searches ---")
    for query in test_queries:
        results = retriever.search(query, top_k=5)
        logger.info("\nQuery: '%s'", query)
        for assessment, score in results:
            logger.info("  [%.3f] %s (%s)", score, assessment.name, assessment.test_type)

    elapsed = time.time() - start
    logger.info("\nIndex built and saved in %.1fs", elapsed)


if __name__ == "__main__":
    main()
