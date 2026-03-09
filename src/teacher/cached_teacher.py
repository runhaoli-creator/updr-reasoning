"""Cached teacher: loads pre-generated traces from JSONL files."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.teacher.base_teacher import BaseTeacher, TeacherTrace
from src.utils.io import read_jsonl, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


class CachedTeacher(BaseTeacher):
    """Teacher that loads traces from a JSONL cache.

    Expected cache format per line:
    {
      "question": "...",
      "draft": "...",
      "is_uncertain": true/false,
      "critique": "...",
      "verification": "...",
      "repair": "...",
      "final_answer": "...",
      ...
    }
    """

    def __init__(self, cache_path: str | Path, fallback_teacher: BaseTeacher | None = None):
        self.cache_path = Path(cache_path)
        self.fallback = fallback_teacher
        self._cache: dict[str, dict] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            records = read_jsonl(self.cache_path)
            for r in records:
                key = r.get("question", "")[:200].strip()
                self._cache[key] = r
            logger.info(f"Loaded {len(self._cache)} cached teacher traces from {self.cache_path}")
        else:
            logger.warning(f"Cache file not found: {self.cache_path}")

    def generate_trace(
        self,
        question: str,
        ground_truth: str,
        choices: Optional[list[str]] = None,
        first_pass_draft: Optional[str] = None,
        is_first_pass_correct: Optional[bool] = None,
    ) -> TeacherTrace:
        key = question[:200].strip()

        if key in self._cache:
            r = self._cache[key]
            return TeacherTrace(
                question=question,
                draft=r.get("draft", ""),
                is_uncertain=r.get("is_uncertain", False),
                uncertainty_reason=r.get("uncertainty_reason", ""),
                critique=r.get("critique", ""),
                verification=r.get("verification", ""),
                repair=r.get("repair", ""),
                final_answer=r.get("final_answer", ground_truth),
                raw_text=r.get("raw_text", ""),
            )

        if self.fallback:
            trace = self.fallback.generate_trace(
                question, ground_truth, choices, first_pass_draft, is_first_pass_correct
            )
            # Cache for future use
            self._cache[key] = trace.to_dict()
            return trace

        # Return a minimal trace
        logger.warning(f"No cache entry for question (truncated): {key[:50]}...")
        return TeacherTrace(
            question=question,
            draft=first_pass_draft or "",
            is_uncertain=not (is_first_pass_correct or False),
            final_answer=ground_truth,
        )

    def save_cache(self, path: str | Path | None = None) -> None:
        """Save current cache to disk."""
        out = path or self.cache_path
        records = list(self._cache.values())
        write_jsonl(records, out)
        logger.info(f"Saved {len(records)} traces to {out}")
