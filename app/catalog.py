"""
Catalog loader for the SHL product catalog.

Reads the scraped catalog JSON, validates entries, and provides lookup
utilities. The catalog is the single source of truth — the agent must
never recommend assessments not present here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Mapping from catalog `keys` values to single-letter test_type codes.
# The response schema requires a compact code per recommendation.
TEST_TYPE_MAP: dict[str, str] = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Simulations": "S",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}

# Default catalog path relative to project root
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


@dataclass
class Assessment:
    """A single assessment from the SHL product catalog."""

    entity_id: str
    name: str
    url: str  # renamed from `link` for API consistency
    description: str
    job_levels: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    duration: str = ""
    remote: str = "yes"
    adaptive: str = "no"
    keys: list[str] = field(default_factory=list)

    @property
    def test_type(self) -> str:
       
        for key in self.keys:
            code = TEST_TYPE_MAP.get(key)
            if code:
                return code
        return "K"

    @property
    def all_test_types(self) -> list[str]:
       
        codes = []
        for key in self.keys:
            code = TEST_TYPE_MAP.get(key)
            if code and code not in codes:
                codes.append(code)
        return codes if codes else ["K"]

    def build_search_text(self) -> str:
       
        parts = [
            self.name,
            self.description,
            f"Categories: {', '.join(self.keys)}",
            f"Job levels: {', '.join(self.job_levels)}",
        ]
        if self.duration:
            parts.append(f"Duration: {self.duration}")
        if self.languages:
            parts.append(f"Languages: {', '.join(self.languages)}")
        if self.adaptive == "yes":
            parts.append("Adaptive test")
        if self.remote == "yes":
            parts.append("Remote/online test")
        return " | ".join(parts)

    def to_context_string(self) -> str:
        """Format for injection into the LLM prompt as retrieval context."""
        duration_str = f", Duration: {self.duration}" if self.duration else ""
        adaptive_str = ", Adaptive" if self.adaptive == "yes" else ""
        types_str = ", ".join(self.keys)
        levels_str = ", ".join(self.job_levels) if self.job_levels else "All levels"

        return (
            f"- **{self.name}** [{self.test_type}]\n"
            f"  URL: {self.url}\n"
            f"  Description: {self.description}\n"
            f"  Type: {types_str} | Levels: {levels_str}"
            f"{duration_str}{adaptive_str}"
        )


def _parse_assessment(raw: dict) -> Optional[Assessment]:
    
    try:
        name = raw.get("name", "").strip()
        link = raw.get("link", "").strip()
        description = raw.get("description", "").strip()

        if not name or not link:
            logger.warning("Skipping entry with missing name or link: %s", raw.get("entity_id"))
            return None

        return Assessment(
            entity_id=str(raw.get("entity_id", "")),
            name=name,
            url=link,
            description=description,
            job_levels=raw.get("job_levels", []),
            languages=raw.get("languages", []),
            duration=raw.get("duration", ""),
            remote=raw.get("remote", "yes"),
            adaptive=raw.get("adaptive", "no"),
            keys=raw.get("keys", []),
        )
    except Exception as e:
        logger.warning("Failed to parse catalog entry: %s — %s", raw.get("entity_id"), e)
        return None


class SHLCatalog:
   

    def __init__(self, assessments: list[Assessment]):
        self.assessments = assessments

        # Build lookup indices for validation
        self._by_name: dict[str, Assessment] = {}
        self._by_url: dict[str, Assessment] = {}
        self._by_id: dict[str, Assessment] = {}

        for a in assessments:
            self._by_name[a.name.lower()] = a
            self._by_url[a.url.lower()] = a
            self._by_id[a.entity_id] = a

        logger.info("Catalog loaded: %d assessments", len(self.assessments))

    def get_by_name(self, name: str) -> Optional[Assessment]:
        """Exact case-insensitive lookup by name."""
        return self._by_name.get(name.lower())

    def get_by_url(self, url: str) -> Optional[Assessment]:
        """Exact case-insensitive lookup by URL."""
        return self._by_url.get(url.lower())

    def get_by_id(self, entity_id: str) -> Optional[Assessment]:
        """Exact lookup by entity_id."""
        return self._by_id.get(entity_id)

    def fuzzy_search_by_name(self, query: str, threshold: float = 0.6) -> Optional[Assessment]:
      
        query_tokens = set(query.lower().split())
        best_match = None
        best_score = 0.0

        for a in self.assessments:
            name_tokens = set(a.name.lower().split())
            if not query_tokens or not name_tokens:
                continue
            overlap = len(query_tokens & name_tokens)
            score = overlap / max(len(query_tokens), len(name_tokens))
            if score > best_score and score >= threshold:
                best_score = score
                best_match = a

        return best_match

    def validate_recommendation(self, name: str, url: str) -> Optional[Assessment]:
       
        match = self.get_by_url(url)
        if match:
            return match
        match = self.get_by_name(name)
        if match:
            return match
        return None

    @property
    def unique_keys(self) -> set[str]:
        """All unique category keys across the catalog."""
        keys = set()
        for a in self.assessments:
            keys.update(a.keys)
        return keys

    @property
    def unique_job_levels(self) -> set[str]:
        """All unique job levels across the catalog."""
        levels = set()
        for a in self.assessments:
            levels.update(a.job_levels)
        return levels


def load_catalog(path: Optional[Path] = None) -> SHLCatalog:
    
    catalog_path = path or DEFAULT_CATALOG_PATH

    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

    with open(catalog_path, "r", encoding="utf-8") as f:
        content = f.read()
    raw_data = json.loads(content, strict=False)

    if not isinstance(raw_data, list):
        raise ValueError("Catalog JSON must be a list of assessment objects")

    assessments = []
    for entry in raw_data:
        assessment = _parse_assessment(entry)
        if assessment is not None:
            assessments.append(assessment)

    if not assessments:
        raise ValueError("No valid assessments found in catalog")

    return SHLCatalog(assessments)
