"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Stage 4: REWRITE
  Transform text into AI training data
  (chunks for RAG, Q&A pairs for fine-tuning)
═══════════════════════════════════════════
"""

import logging
import time
from typing import Any, Dict, List, Optional

from .base import BaseProcessor, ProcessingResult

logger = logging.getLogger("openclaw.processor.rewrite")


class Rewriter(BaseProcessor):
    """
    Stage 4: Rewrite content for AI training.

    Outputs:
      - Rewritten text (clean, structured)
      - Chunks (for RAG with embeddings)
      - Q&A pairs (for fine-tuning)
    """

    STAGE_NAME = "rewrite"

    def __init__(self, gemini_client, token_manager, config):
        super().__init__(gemini_client, token_manager, config)
        self.chunk_size = int(config.get("processing.chunk_size", 512))
        self.chunk_overlap = int(config.get("processing.chunk_overlap", 50))
        self.qa_count = int(config.get("processing.qa_pairs_per_doc", 5))

    def _default_prompt(self) -> str:
        return (
            "Transform this text into AI training data. "
            "Domain: {domain}. Language: {language}.\n\n"
            "Create:\n"
            "1. Rewritten text (clear, structured)\n"
            "2. {chunk_size}-token chunks for RAG\n"
            "3. {qa_count} Q&A pairs for fine-tuning\n\n"
            "Output valid JSON:\n"
            '{{"rewritten_text": "...", '
            '"chunks": [{{"chunk_id": "chunk_001", "content": "...", '
            '"token_estimate": 256, "topic": "..."}}], '
            '"qa_pairs": [{{"question": "...", "answer": "...", '
            '"difficulty": "easy", "type": "factual"}}]}}\n\n'
            "Summary context:\n{summary}\n\n"
            "Full text:\n---\n{text}\n---"
        )

    def process(
        self,
        text: str,
        summary: str = "",
        summary_data: Optional[Dict] = None,
        filename: str = "unknown",
    ) -> ProcessingResult:
        """
        Rewrite text into AI training data.

        Args:
            text: Cleaned text to rewrite
            summary: Summary text from Stage 3
            summary_data: Structured summary data from Stage 3
            filename: Source filename for logging

        Returns:
            ProcessingResult with chunks and Q&A pairs
        """
        start_time = time.time()
        logger.info(
            "✍️  Rewriting: %s (%d chars, chunk_size=%d, qa=%d)",
            filename, len(text), self.chunk_size, self.qa_count,
        )

        if not text or not text.strip():
            return self._make_result(
                success=False,
                error="Empty input text for rewriting",
                duration=time.time() - start_time,
            )

        try:
            # ── Budget check ──
            estimated_tokens = self.gemini.estimate_tokens(text)
            if not self._check_budget(estimated_tokens * 3):
                # Fallback: basic chunking without AI
                logger.warning("Budget exceeded, using basic chunking")
                fallback = self._basic_chunking(text)
                return self._make_result(
                    success=True,
                    text=text,
                    data=fallback,
                    error="Budget exceeded - basic chunking only",
                    duration=time.time() - start_time,
                )

            # ── Truncate for very long text ──
            max_chars = 80000
            input_text = text
            if len(text) > max_chars:
                logger.warning(
                    "Text too long (%d chars), truncating to %d for rewrite",
                    len(text), max_chars,
                )
                input_text = text[:max_chars] + "\n\n[... TRUNCATED ...]"

            # ── Build prompt with summary context ──
            summary_context = summary or ""
            if summary_data:
                topics = summary_data.get("main_topics", [])
                if topics:
                    summary_context += f"\nTopics: {', '.join(topics)}"

            prompt = self._build_prompt(
                text=input_text,
                summary=summary_context,
            )

            # ── Call Gemini API ──
            response = self.gemini.generate_text(
                prompt=prompt,
                json_mode=True,
            )

            # Record usage
            self.tokens.record_usage(
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
            )

            # ── Parse response ──
            response_text = response.get("text", "")
            parsed = self.gemini.parse_json_response(response_text)

            if parsed.get("parse_error"):
                logger.warning(
                    "JSON parse failed for rewrite of %s, using fallback",
                    filename,
                )
                fallback = self._basic_chunking(text)
                fallback["rewritten_text"] = response_text[:5000]
                parsed = fallback

            # ── Normalize & Validate ──
            rewrite_data = self._normalize_data(parsed, text)

            rewritten_text = rewrite_data.get("rewritten_text", text)

            duration = time.time() - start_time
            logger.info(
                "✅ Rewrite done: %s | %d chunks | %d Q&A pairs | %.1fs",
                filename,
                len(rewrite_data.get("chunks", [])),
                len(rewrite_data.get("qa_pairs", [])),
                duration,
            )

            return self._make_result(
                success=True,
                text=rewritten_text,
                data=rewrite_data,
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
                duration=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error("❌ Rewrite failed for %s: %s", filename, str(e))
            fallback = self._basic_chunking(text)
            return self._make_result(
                success=False,
                text=text,
                data=fallback,
                error=str(e),
                duration=duration,
            )

    # ─── Data Normalization ──────────────────────────────────────────────

    def _normalize_data(
        self,
        parsed: Dict[str, Any],
        original_text: str,
    ) -> Dict[str, Any]:
        """Normalize and validate the rewrite output."""

        # Rewritten text
        rewritten = str(parsed.get("rewritten_text", original_text))

        # Chunks
        raw_chunks = parsed.get("chunks", [])
        chunks = []
        for i, chunk in enumerate(raw_chunks):
            if isinstance(chunk, dict):
                chunks.append({
                    "chunk_id": chunk.get(
                        "chunk_id", f"chunk_{i+1:03d}"
                    ),
                    "content": str(chunk.get("content", "")),
                    "token_estimate": int(
                        chunk.get("token_estimate", 0)
                    ),
                    "topic": str(chunk.get("topic", "")),
                })
            elif isinstance(chunk, str):
                chunks.append({
                    "chunk_id": f"chunk_{i+1:03d}",
                    "content": chunk,
                    "token_estimate": self.gemini.estimate_tokens(chunk),
                    "topic": "",
                })

        # If no chunks were generated, do basic chunking
        if not chunks:
            basic = self._basic_chunking(rewritten or original_text)
            chunks = basic["chunks"]

        # Q&A pairs
        raw_qa = parsed.get("qa_pairs", [])
        qa_pairs = []
        for qa in raw_qa:
            if isinstance(qa, dict) and qa.get("question") and qa.get("answer"):
                qa_pairs.append({
                    "question": str(qa["question"]),
                    "answer": str(qa["answer"]),
                    "difficulty": str(
                        qa.get("difficulty", "medium")
                    ),
                    "type": str(
                        qa.get("type", "factual")
                    ),
                })

        return {
            "rewritten_text": rewritten,
            "chunks": chunks,
            "qa_pairs": qa_pairs,
        }

    # ─── Fallback: Basic Chunking (no API) ───────────────────────────────

    def _basic_chunking(self, text: str) -> Dict[str, Any]:
        """
        Split text into chunks without AI.
        Used as fallback when budget is exceeded or API fails.
        """
        if not text:
            return {
                "rewritten_text": "",
                "chunks": [],
                "qa_pairs": [],
            }

        chunks = []
        words = text.split()

        # Estimate words per chunk (rough: 1 token ≈ 0.75 words for Vietnamese)
        words_per_chunk = int(self.chunk_size * 0.75)
        overlap_words = int(self.chunk_overlap * 0.75)

        if words_per_chunk < 10:
            words_per_chunk = 50

        idx = 0
        chunk_num = 0

        while idx < len(words):
            chunk_num += 1
            end = min(idx + words_per_chunk, len(words))
            chunk_words = words[idx:end]
            chunk_text = " ".join(chunk_words)

            chunks.append({
                "chunk_id": f"chunk_{chunk_num:03d}",
                "content": chunk_text,
                "token_estimate": self.gemini.estimate_tokens(chunk_text),
                "topic": "",
            })

            # Move forward, accounting for overlap
            idx = end - overlap_words if end < len(words) else end

        logger.debug(
            "Basic chunking: %d words → %d chunks (size=%d, overlap=%d)",
            len(words), len(chunks), words_per_chunk, overlap_words,
        )

        return {
            "rewritten_text": text,
            "chunks": chunks,
            "qa_pairs": [],
        }
