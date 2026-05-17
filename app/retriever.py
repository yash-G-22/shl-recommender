"""
Retriever module for the SHL Assessment Recommendation Agent.

Uses sentence-transformers for embedding and FAISS for fast approximate
nearest-neighbor search over the assessment catalog. Supports both
building a fresh index and loading a pre-built one from disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.catalog import Assessment, SHLCatalog

logger = logging.getLogger(__name__)

# Default paths
DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "faiss_index"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class CatalogRetriever:
   

    def __init__(
        self,
        catalog: SHLCatalog,
        index_dir: Optional[Path] = None,
        model_name: str = EMBEDDING_MODEL_NAME,
    ):
        self.catalog = catalog
        self.index_dir = index_dir or DEFAULT_INDEX_DIR
        self.model_name = model_name
        self._model = None
        self._index: Optional[faiss.Index] = None
        self._id_to_assessment: dict[int, Assessment] = {}

        self._load_or_build_index()

    @property
    def model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _load_or_build_index(self) -> None:
        """Try to load a pre-built index from disk; build if not found."""
        index_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "index_metadata.json"

        if index_path.exists() and meta_path.exists():
            try:
                self._load_index(index_path, meta_path)
                logger.info("Loaded pre-built FAISS index from %s", self.index_dir)
                return
            except Exception as e:
                logger.warning("Failed to load index, rebuilding: %s", e)

        self._build_index()

    def _load_index(self, index_path: Path, meta_path: Path) -> None:
        """Load a FAISS index and metadata from disk."""
        self._index = faiss.read_index(str(index_path))

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Rebuild the id-to-assessment mapping
        entity_id_order = metadata["entity_id_order"]
        for idx, eid in enumerate(entity_id_order):
            assessment = self.catalog.get_by_id(eid)
            if assessment:
                self._id_to_assessment[idx] = assessment
            else:
                logger.warning("Index references entity_id %s not in catalog", eid)

    def _build_index(self) -> None:
        """Build a fresh FAISS index from the catalog."""
        logger.info("Building FAISS index for %d assessments...", len(self.catalog.assessments))

        # Build search texts
        texts = []
        for i, assessment in enumerate(self.catalog.assessments):
            self._id_to_assessment[i] = assessment
            texts.append(assessment.build_search_text())

        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=64,
            normalize_embeddings=True,
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index (Inner Product for cosine similarity on normalized vectors)
        dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dimension)
        self._index.add(embeddings)

        logger.info("FAISS index built: %d vectors, dim=%d", self._index.ntotal, dimension)

        # Persist to disk
        self._save_index()

    def _save_index(self) -> None:
        """Save the FAISS index and metadata to disk."""
        self.index_dir.mkdir(parents=True, exist_ok=True)

        index_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "index_metadata.json"

        faiss.write_index(self._index, str(index_path))

        metadata = {
            "model_name": self.model_name,
            "num_vectors": self._index.ntotal,
            "entity_id_order": [
                self._id_to_assessment[i].entity_id
                for i in range(len(self._id_to_assessment))
            ],
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info("FAISS index saved to %s", self.index_dir)

    def search(self, query: str, top_k: int = 20) -> list[tuple[Assessment, float]]:
        
        if self._index is None or self._index.ntotal == 0:
            logger.warning("FAISS index is empty, returning no results")
            return []

        # Embed the query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        )
        query_embedding = np.array(query_embedding, dtype=np.float32)

        # Search
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            assessment = self._id_to_assessment.get(int(idx))
            if assessment:
                results.append((assessment, float(score)))

        return results

    def search_with_filters(
        self,
        query: str,
        top_k: int = 20,
        job_level: Optional[str] = None,
        language: Optional[str] = None,
        test_type_key: Optional[str] = None,
        max_duration_minutes: Optional[int] = None,
    ) -> list[tuple[Assessment, float]]:
      
        # Over-retrieve to compensate for filtering
        raw_results = self.search(query, top_k=top_k * 3)

        filtered = []
        for assessment, score in raw_results:
            # Apply filters
            if job_level and job_level.lower() not in [
                jl.lower() for jl in assessment.job_levels
            ]:
                continue
            if language and language.lower() not in [
                lang.lower() for lang in assessment.languages
            ]:
                continue
            if test_type_key and test_type_key.lower() not in [
                k.lower() for k in assessment.keys
            ]:
                continue
            if max_duration_minutes and assessment.duration:
                try:
                    dur_str = assessment.duration.lower().replace("minutes", "").strip()
                    dur_val = int(dur_str)
                    if dur_val > max_duration_minutes:
                        continue
                except (ValueError, AttributeError):
                    pass  # Can't parse duration, don't filter

            filtered.append((assessment, score))

            if len(filtered) >= top_k:
                break

        return filtered

    def get_context_for_query(self, query: str, top_k: int = 20) -> str:
      
        results = self.search(query, top_k=top_k)

        if not results:
            return "No matching assessments found in the catalog."

        lines = [f"Retrieved {len(results)} relevant assessments from the SHL catalog:\n"]
        for i, (assessment, score) in enumerate(results, 1):
            lines.append(f"{i}. {assessment.to_context_string()}")

        return "\n".join(lines)
