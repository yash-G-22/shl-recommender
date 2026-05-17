

import json
import logging
import sys
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CATALOG_URL = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


def main():
    """Download the SHL catalog JSON and save locally."""
    logger.info("Downloading SHL catalog from %s", CATALOG_URL)

    response = httpx.get(CATALOG_URL, timeout=30.0)
    response.raise_for_status()

    catalog = response.json()
    logger.info("Downloaded %d assessment entries", len(catalog))

    # Validate basic structure
    for entry in catalog[:3]:
        assert "entity_id" in entry, "Missing entity_id"
        assert "name" in entry, "Missing name"
        assert "link" in entry, "Missing link"
        logger.info("  Sample: %s — %s", entry["entity_id"], entry["name"])

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    logger.info("Catalog saved to %s (%d bytes)", OUTPUT_PATH, OUTPUT_PATH.stat().st_size)


if __name__ == "__main__":
    main()
