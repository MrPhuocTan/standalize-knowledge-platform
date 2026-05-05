"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Stage 3: SUMMARIZE
  Summarize text, extract key information
═══════════════════════════════════════════
"""

import logging
import time
from typing import Any, Dict, Optional

from .base import BaseProcessor, ProcessingResult

logger = logging.getLogger("openclaw.processor.summarize")


class Summarizer(BaseProcessor):
    """
    Stage 3: Summarize document and extract structured information.

    Outputs:
      - Summary text
      - Document type classification
      - Key entities (people, orgs, dates, locations)
      - Key points
      - Data quality score
    """

    STAGE_NAME = "summarize"

    # Expected JSON keys in response
    EXPECTED_KEYS = [
        "summary", "document_type", "main_topics",
        "key_entities", "key_points",
    ]

    def _default_prompt(self) -> str:
        return (
            "Summarize the following text. Extract key points and entities. "
            "Domain: {domain}. Language: {language}.\n\n"
            "Output valid JSON:\n"
            '{{"summary": "...", "document_type": "...", '
            '"main_topics": ["..."], '
            '"key_entities": {{"people": [], "organizations": [], '
            '"dates": [], "locations": [], "concepts": []}}, '
            '"key_points": ["..."], '
            '"data_quality_score": 0.85}}\n\n'
            "Text:\n---\n{text}\n---"
        )

    def process(
        self,
        text: str,
        filename: str = "unknown",
    ) -> ProcessingResult:
        """
        Summarize the input text.

        Args:
            text: Cleaned text to summarize
            filename: Source filename for logging

        Returns:
            ProcessingResult with summary and structured data
        """
        start_time = time.time()
        logger.info("📝 Summarizing: %s (%d chars)", filename, len(text))

        if not text or not text.strip():
            return self._make_result(
                success=False,
                error="Empty input text for summarization",
                duration=time.time() - start_time,
            )

        # Skip very short text
        if len(text.strip()) < 100:
            logger.info("Text too short for summarization, creating basic summary")
            basic_data = self._basic_summary(text)
            return self._make_result(
                success=True,
                text=text.strip(),
                data=basic_data,
                duration=time.time() - start_time,
            )

        try:
            # ── Budget check ──
            estimated_tokens = self.gemini.estimate_tokens(text)
            if not self._check_budget(estimated_tokens * 2):
                basic_data = self._basic_summary(text)
                return self._make_result(
                    success=True,
                    text=text[:500] + "..." if len(text) > 500 else text,
                    data=basic_data,
                    error="Budget exceeded - basic summary only",
                    duration=time.time() - start_time,
                )

            # ── Truncate if text is very long ──
            max_chars = 100000  # ~33k tokens
            input_text = text
            if len(text) > max_chars:
                logger.warning(
                    "Text too long (%d chars), truncating to %d",
                    len(text), max_chars,
                )
                input_text = text[:max_chars] + "\n\n[... TRUNCATED ...]"

            # ── Call Gemini API ──
            prompt = self._build_prompt(text=input_text)

            response = self.gemini.generate_text(
                prompt=prompt,
                json_mode=True,
            )

            # Record usage
            self.tokens.record_usage(
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
            )

            # ── Parse JSON response ──
            response_text = response.get("text", "")
            parsed = self.gemini.parse_json_response(response_text)

            # Validate parsed data
            if parsed.get("parse_error"):
                logger.warning(
                    "JSON parse failed for %s, extracting what we can",
                    filename,
                )
                parsed = self._extract_fallback(response_text)

            # Ensure required fields
            summary_data = self._normalize_data(parsed)

            summary_text = summary_data.get("summary", "")

            duration = time.time() - start_time
            logger.info(
                "✅ Summary done: %s | %d chars → %d char summary | "
                "%d topics | %d key points | %.1fs",
                filename, len(text), len(summary_text),
                len(summary_data.get("main_topics", [])),
                len(summary_data.get("key_points", [])),
                duration,
            )

            return self._make_result(
                success=True,
                text=summary_text,
                data=summary_data,
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
                duration=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error("❌ Summarize failed for %s: %s", filename, str(e))
            basic_data = self._basic_summary(text)
            return self._make_result(
                success=False,
                text=text[:500] + "..." if len(text) > 500 else text,
                data=basic_data,
                error=str(e),
                duration=duration,
            )

    # ─── Data Normalization ──────────────────────────────────────────────

    def _normalize_data(self, parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure all expected fields exist with proper types."""
        normalized = {
            "summary": str(parsed.get("summary", "")),
            "document_type": str(parsed.get("document_type", "unknown")),
            "main_topics": list(parsed.get("main_topics", [])),
            "key_entities": {
                "people": list(
                    parsed.get("key_entities", {}).get("people", [])
                ),
                "organizations": list(
                    parsed.get("key_entities", {}).get("organizations", [])
                ),
                "dates": list(
                    parsed.get("key_entities", {}).get("dates", [])
                ),
                "locations": list(
                    parsed.get("key_entities", {}).get("locations", [])
                ),
                "concepts": list(
                    parsed.get("key_entities", {}).get("concepts", [])
                ),
            },
            "key_points": list(parsed.get("key_points", [])),
            "data_quality_score": float(
                parsed.get("data_quality_score", 0.5)
            ),
        }
        return normalized

    def _basic_summary(self, text: str) -> Dict[str, Any]:
        """Create a minimal summary without API call."""
        words = text.split()
        summary = " ".join(words[:100]) + ("..." if len(words) > 100 else "")
        return {
            "summary": summary,
            "document_type": "unknown",
            "main_topics": [],
            "key_entities": {
                "people": [],
                "organizations": [],
                "dates": [],
                "locations": [],
                "concepts": [],
            },
            "key_points": [],
            "data_quality_score": 0.3,
        }

    def _extract_fallback(self, text: str) -> Dict[str, Any]:
        """Try to extract summary from non-JSON response."""
        return {
            "summary": text[:2000] if text else "",
            "document_type": "unknown",
            "main_topics": [],
            "key_entities": {
                "people": [],
                "organizations": [],
                "dates": [],
                "locations": [],
                "concepts": [],
            },
            "key_points": [],
            "data_quality_score": 0.3,
        }
