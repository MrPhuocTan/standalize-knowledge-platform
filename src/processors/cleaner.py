"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Stage 1: CLEAN
  Clean raw text, fix encoding, remove PII
═══════════════════════════════════════════
"""

import logging
import re
import time
from typing import Optional

from .base import BaseProcessor, ProcessingResult

logger = logging.getLogger("openclaw.processor.clean")


class Cleaner(BaseProcessor):
    """
    Stage 1: Clean raw text.

    Operations:
      1. Pre-clean (regex-based, no API call)
      2. AI-powered deep clean via Gemini
      3. Post-clean validation

    Gemini handles:
      - Fix encoding errors / garbled chars
      - Remove PII (names, phones, emails, etc.)
      - Fix OCR artifacts
      - Normalize formatting
    """

    STAGE_NAME = "clean"

    # ─── Pre-Clean Patterns (regex, free) ────────────────────────────────

    # Excessive whitespace
    RE_MULTI_SPACES = re.compile(r"[ \t]{3,}")
    RE_MULTI_NEWLINES = re.compile(r"\n{4,}")

    # Common document artifacts
    RE_PAGE_NUMBERS = re.compile(
        r"^[\s]*[-–—]?\s*(?:page|trang|p\.?)\s*\d+\s*(?:of|/|trên)?\s*\d*\s*[-–—]?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    RE_HEADERS_FOOTERS = re.compile(
        r"^[\s]*(?:confidential|draft|internal use only|bản nháp|mật)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )

    # Control characters (except newline, tab)
    RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

    # Repeated symbols (decorative lines)
    RE_DECORATIVE = re.compile(r"[=\-_*#~]{10,}")

    # ─── Min Text Length ─────────────────────────────────────────────────
    MIN_TEXT_FOR_AI = 50  # Don't call API for very short text

    def _default_prompt(self) -> str:
        return (
            "Clean the following text. Fix encoding errors, remove redundant "
            "whitespace, remove PII (replace with [NAME], [PHONE], [EMAIL], "
            "[ADDRESS], [ID]). Keep all meaningful content. "
            "Domain: {domain}. Language: {language}.\n\n"
            "Text:\n---\n{text}\n---\n\n"
            "Return ONLY the cleaned text."
        )

    def process(
        self,
        text: str,
        filename: str = "unknown",
    ) -> ProcessingResult:
        """
        Clean the input text.

        Args:
            text: Raw text to clean
            filename: Source filename for logging

        Returns:
            ProcessingResult with cleaned text
        """
        start_time = time.time()
        logger.info("🧹 Cleaning: %s (%d chars)", filename, len(text))

        if not text or not text.strip():
            return self._make_result(
                success=False,
                error="Empty input text",
                duration=time.time() - start_time,
            )

        try:
            # ── Step 1: Pre-clean (free, no API) ──
            pre_cleaned = self._pre_clean(text)
            logger.debug(
                "Pre-clean: %d → %d chars (-%d)",
                len(text), len(pre_cleaned), len(text) - len(pre_cleaned),
            )

            # ── Step 2: If text is too short, skip AI ──
            if len(pre_cleaned.strip()) < self.MIN_TEXT_FOR_AI:
                logger.debug("Text too short for AI clean, returning pre-cleaned")
                return self._make_result(
                    success=True,
                    text=pre_cleaned.strip(),
                    duration=time.time() - start_time,
                )

            # ── Step 3: Budget check ──
            estimated_tokens = self.gemini.estimate_tokens(pre_cleaned)
            if not self._check_budget(estimated_tokens * 2):
                logger.warning("Budget exceeded, returning pre-cleaned text only")
                return self._make_result(
                    success=True,
                    text=pre_cleaned.strip(),
                    error="Budget exceeded - AI clean skipped",
                    duration=time.time() - start_time,
                )

            # ── Step 4: AI Clean via Gemini ──
            prompt = self._build_prompt(text=pre_cleaned)

            response = self.gemini.generate_text(
                prompt=prompt,
                json_mode=False,
            )

            # Record usage
            self.tokens.record_usage(
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
            )

            cleaned_text = response.get("text", "").strip()

            # ── Step 5: Post-validation ──
            if not cleaned_text or len(cleaned_text) < 10:
                logger.warning("AI returned empty/short result, using pre-cleaned")
                cleaned_text = pre_cleaned.strip()

            # Sanity check: cleaned shouldn't be way shorter than original
            if len(cleaned_text) < len(pre_cleaned) * 0.1:
                logger.warning(
                    "AI cleaned text is suspiciously short (%d vs %d chars)",
                    len(cleaned_text), len(pre_cleaned),
                )

            duration = time.time() - start_time
            logger.info(
                "✅ Clean done: %s | %d→%d chars | %d tokens | %.1fs",
                filename, len(text), len(cleaned_text),
                response.get("input_tokens", 0) + response.get("output_tokens", 0),
                duration,
            )

            return self._make_result(
                success=True,
                text=cleaned_text,
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
                duration=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error("❌ Clean failed for %s: %s", filename, str(e))
            return self._make_result(
                success=False,
                text=self._pre_clean(text) if text else "",
                error=str(e),
                duration=duration,
            )

    # ─── Pre-Clean (regex, no API cost) ──────────────────────────────────

    def _pre_clean(self, text: str) -> str:
        """
        Basic cleaning with regex. Free, no API call.
        Runs before sending to Gemini.
        """
        if not text:
            return ""

        result = text

        # Remove control characters
        result = self.RE_CONTROL_CHARS.sub("", result)

        # Remove decorative lines
        result = self.RE_DECORATIVE.sub("", result)

        # Remove page numbers
        result = self.RE_PAGE_NUMBERS.sub("", result)

        # Remove common headers/footers
        result = self.RE_HEADERS_FOOTERS.sub("", result)

        # Normalize whitespace
        result = self.RE_MULTI_SPACES.sub("  ", result)
        result = self.RE_MULTI_NEWLINES.sub("\n\n\n", result)

        # Strip trailing spaces on each line
        lines = result.split("\n")
        lines = [line.rstrip() for line in lines]
        result = "\n".join(lines)

        # Strip leading/trailing
        result = result.strip()

        return result
