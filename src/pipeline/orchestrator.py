"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Orchestrator
  Main pipeline controller that runs all
  processing stages on all files
═══════════════════════════════════════════
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ..config_parser import ConfigParser
from ..core.gemini_client import GeminiClient
from ..core.token_manager import TokenManager, BudgetExceededError
from ..processors.cleaner import Cleaner
from ..processors.ocr import OCRProcessor
from ..processors.summarizer import Summarizer
from ..processors.rewriter import Rewriter
from ..processors.base import ProcessingResult
from .file_handler import FileHandler, FileInfo

logger = logging.getLogger("openclaw.orchestrator")


class ProcessedFile:
    """Result of processing a single file through the pipeline."""

    def __init__(self, file_info: FileInfo):
        self.file_info = file_info
        self.id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        self.completed_at: Optional[datetime] = None

        # Stage results
        self.original_text: str = ""
        self.cleaned_text: str = ""
        self.ocr_text: str = ""
        self.summary_text: str = ""
        self.summary_data: Dict[str, Any] = {}
        self.rewritten_text: str = ""
        self.rewrite_data: Dict[str, Any] = {}

        # Tracking
        self.stages_completed: List[str] = []
        self.stage_results: Dict[str, Dict] = {}
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_duration: float = 0.0
        self.success: bool = False
        self.errors: List[str] = []

    def add_stage_result(self, result: ProcessingResult):
        """Record a stage result."""
        self.stage_results[result.stage] = result.to_dict()
        self.total_input_tokens += result.input_tokens
        self.total_output_tokens += result.output_tokens
        self.total_duration += result.duration_seconds

        if result.success:
            self.stages_completed.append(result.stage)
        if result.error:
            self.errors.append(f"[{result.stage}] {result.error}")

    def to_output_dict(self, include_original: bool = False) -> Dict[str, Any]:
        """Convert to output format for JSONL export."""
        output = {
            "id": self.id,
            "source_file": self.file_info.filename,
        }

        if include_original:
            output["original_text"] = self.original_text

        output["cleaned_text"] = self.cleaned_text or self.ocr_text or self.original_text
        output["summary"] = self.summary_text
        output["rewritten"] = self.rewritten_text

        # Chunks for RAG
        output["chunks"] = self.rewrite_data.get("chunks", [])

        # Q&A pairs for fine-tuning
        output["qa_pairs"] = self.rewrite_data.get("qa_pairs", [])

        # Metadata
        output["metadata"] = {
            "domain": "",  # filled by caller
            "language": "",  # filled by caller
            "tokens_used": self.total_input_tokens + self.total_output_tokens,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "processed_at": self.completed_at.isoformat() if self.completed_at else "",
            "duration_seconds": round(self.total_duration, 2),
            "stages_completed": self.stages_completed,
            "source_file_size": self.file_info.size_bytes,
            "source_file_type": self.file_info.extension,
            "errors": self.errors if self.errors else None,
        }

        return output


class PipelineOrchestrator:
    """
    Main pipeline controller.

    Orchestrates:
      1. File scanning
      2. Per-file processing through 4 stages
      3. Result collection
      4. Progress callbacks
    """

    def __init__(self, config: ConfigParser):
        """
        Initialize the pipeline.

        Args:
            config: Parsed configuration
        """
        self.config = config

        # Init core components
        self.gemini = GeminiClient(config)
        self.tokens = TokenManager(config)
        self.file_handler = FileHandler(config)

        # Init processors
        self.cleaner = Cleaner(self.gemini, self.tokens, config)
        self.ocr = OCRProcessor(self.gemini, self.tokens, config)
        self.summarizer = Summarizer(self.gemini, self.tokens, config)
        self.rewriter = Rewriter(self.gemini, self.tokens, config)

        # Pipeline settings
        self.enable_clean = config.is_stage_enabled("clean")
        self.enable_ocr = config.is_stage_enabled("ocr")
        self.enable_summarize = config.is_stage_enabled("summarize")
        self.enable_rewrite = config.is_stage_enabled("rewrite")
        self.include_original = bool(config.get("output.include_original", False))

        # Results
        self.results: List[ProcessedFile] = []
        self._is_running = False
        self._should_stop = False

        # Progress callback
        self._progress_callback: Optional[Callable] = None

        logger.info(
            "Pipeline initialized: clean=%s, ocr=%s, summarize=%s, rewrite=%s",
            self.enable_clean, self.enable_ocr,
            self.enable_summarize, self.enable_rewrite,
        )

    # ─── Main Pipeline ───────────────────────────────────────────────────

    def run(
        self,
        input_dir: str,
        progress_callback: Optional[Callable] = None,
    ) -> List[ProcessedFile]:
        """
        Run the full pipeline on a directory.

        Args:
            input_dir: Path to directory with input files
            progress_callback: Optional callback(current, total, filename, status)

        Returns:
            List of ProcessedFile results
        """
        self._is_running = True
        self._should_stop = False
        self._progress_callback = progress_callback
        self.results = []

        pipeline_start = time.time()

        logger.info("=" * 60)
        logger.info("🚀 PIPELINE START: %s", input_dir)
        logger.info("=" * 60)

        try:
            # ── Step 1: Scan files ──
            files = self.file_handler.scan_directory(input_dir)
            if not files:
                logger.warning("No valid files found in %s", input_dir)
                self._is_running = False
                return []

            total_files = len(files)
            logger.info("📂 Found %d files to process", total_files)

            # ── Step 2: Process each file ──
            for idx, file_info in enumerate(files):
                if self._should_stop:
                    logger.info("⏹ Pipeline stopped by user")
                    break

                # Check budget before processing
                if not self.tokens.can_proceed():
                    logger.warning(
                        "🛑 Budget exceeded after %d/%d files",
                        idx, total_files,
                    )
                    break

                # Progress callback
                self._report_progress(
                    current=idx + 1,
                    total=total_files,
                    filename=file_info.filename,
                    status="processing",
                )

                # Process single file
                result = self._process_file(file_info)
                self.results.append(result)

                # Progress callback - done
                status = "done" if result.success else "error"
                self._report_progress(
                    current=idx + 1,
                    total=total_files,
                    filename=file_info.filename,
                    status=status,
                )

            # ── Step 3: Summary ──
            pipeline_duration = time.time() - pipeline_start
            self._log_summary(pipeline_duration)

        except Exception as e:
            logger.error("Pipeline error: %s", str(e), exc_info=True)
        finally:
            self._is_running = False

        return self.results

    def _process_file(self, file_info: FileInfo) -> ProcessedFile:
        """
        Process a single file through all enabled stages.

        Flow:
          Read → Clean → OCR → Summarize → Rewrite
        """
        processed = ProcessedFile(file_info)
        logger.info("─" * 50)
        logger.info("📄 Processing: %s (%.1f KB)", file_info.filename, file_info.size_bytes / 1024)

        try:
            # ── Read file ──
            content = self.file_handler.read_file(file_info)

            if not content["success"] and not content.get("pdf_images"):
                logger.warning(
                    "Failed to read %s: %s",
                    file_info.filename, content.get("error"),
                )
                processed.errors.append(f"Read error: {content.get('error')}")
                processed.completed_at = datetime.now(timezone.utc)
                return processed

            # Store original text
            processed.original_text = content.get("text", "")
            working_text = processed.original_text

            # ── Stage 2: OCR (if image or scanned PDF) ──
            if self.enable_ocr:
                ocr_result = None

                if content.get("image_data"):
                    # Direct image file
                    ocr_result = self.ocr.process(
                        image_data=content["image_data"],
                        mime_type=content.get("image_mime", "image/png"),
                        filename=file_info.filename,
                    )
                elif content.get("pdf_images"):
                    # Scanned PDF pages
                    ocr_result = self.ocr.process_pdf_pages(
                        images=content["pdf_images"],
                        filename=file_info.filename,
                    )

                if ocr_result:
                    processed.add_stage_result(ocr_result)
                    if ocr_result.success and ocr_result.text:
                        processed.ocr_text = ocr_result.text
                        working_text = ocr_result.text

            # If we still have no text, skip further processing
            if not working_text or not working_text.strip():
                logger.warning(
                    "No text content for %s, skipping further stages",
                    file_info.filename,
                )
                processed.errors.append("No text content available")
                processed.completed_at = datetime.now(timezone.utc)
                return processed

            # ── Stage 1: Clean ──
            if self.enable_clean:
                clean_result = self.cleaner.process(
                    text=working_text,
                    filename=file_info.filename,
                )
                processed.add_stage_result(clean_result)

                if clean_result.success and clean_result.text:
                    processed.cleaned_text = clean_result.text
                    working_text = clean_result.text
                else:
                    processed.cleaned_text = working_text

            # ── Stage 3: Summarize ──
            if self.enable_summarize:
                summary_result = self.summarizer.process(
                    text=working_text,
                    filename=file_info.filename,
                )
                processed.add_stage_result(summary_result)

                if summary_result.success:
                    processed.summary_text = summary_result.text
                    processed.summary_data = summary_result.data

            # ── Stage 4: Rewrite ──
            if self.enable_rewrite:
                rewrite_result = self.rewriter.process(
                    text=working_text,
                    summary=processed.summary_text,
                    summary_data=processed.summary_data,
                    filename=file_info.filename,
                )
                processed.add_stage_result(rewrite_result)

                if rewrite_result.success:
                    processed.rewritten_text = rewrite_result.text
                    processed.rewrite_data = rewrite_result.data

            # Mark success if at least one stage completed
            processed.success = len(processed.stages_completed) > 0

            # Record file completion in token manager
            self.tokens.record_usage(
                input_tokens=0,
                output_tokens=0,
                is_new_file=True,
            )

        except BudgetExceededError as e:
            logger.warning("Budget exceeded while processing %s: %s", file_info.filename, e)
            processed.errors.append(f"Budget exceeded: {e}")
        except Exception as e:
            logger.error(
                "Error processing %s: %s",
                file_info.filename, str(e), exc_info=True,
            )
            processed.errors.append(f"Processing error: {e}")

        processed.completed_at = datetime.now(timezone.utc)

        status = "✅" if processed.success else "❌"
        logger.info(
            "%s %s | stages=%s | tokens=%d | %.1fs",
            status, file_info.filename,
            processed.stages_completed,
            processed.total_input_tokens + processed.total_output_tokens,
            processed.total_duration,
        )

        return processed

    # ─── Progress & Control ──────────────────────────────────────────────

    def _report_progress(
        self,
        current: int,
        total: int,
        filename: str,
        status: str,
    ):
        """Report progress via callback."""
        if self._progress_callback:
            try:
                self._progress_callback(current, total, filename, status)
            except Exception as e:
                logger.debug("Progress callback error: %s", e)

    def stop(self):
        """Request pipeline to stop after current file."""
        self._should_stop = True
        logger.info("Stop requested")

    @property
    def is_running(self) -> bool:
        return self._is_running

    # ─── Results Export ──────────────────────────────────────────────────

    def get_output_records(self) -> List[Dict[str, Any]]:
        """Get all results as output-ready dictionaries."""
        records = []
        for processed in self.results:
            record = processed.to_output_dict(
                include_original=self.include_original,
            )
            # Add config metadata
            record["metadata"]["domain"] = self.config.domain
            record["metadata"]["language"] = self.config.language
            records.append(record)
        return records

    # ─── Logging ─────────────────────────────────────────────────────────

    def _log_summary(self, duration: float):
        """Log pipeline completion summary."""
        total = len(self.results)
        success = sum(1 for r in self.results if r.success)
        failed = total - success

        total_tokens = sum(
            r.total_input_tokens + r.total_output_tokens
            for r in self.results
        )

        usage = self.tokens.get_usage_report()

        logger.info("=" * 60)
        logger.info("📊 PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info("  Files:    %d total | %d success | %d failed", total, success, failed)
        logger.info("  Tokens:   %d total", total_tokens)
        logger.info("  Cost:     $%.4f today", usage["daily"]["cost_today"])
        logger.info("  Duration: %.1fs (%.1fs avg per file)", duration, duration / max(total, 1))
        logger.info("=" * 60)

    def get_summary(self) -> Dict[str, Any]:
        """Get pipeline summary as dict."""
        total = len(self.results)
        success = sum(1 for r in self.results if r.success)

        total_input_tokens = sum(r.total_input_tokens for r in self.results)
        total_output_tokens = sum(r.total_output_tokens for r in self.results)

        usage = self.tokens.get_usage_report()

        return {
            "files_total": total,
            "files_success": success,
            "files_failed": total - success,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "cost_today_usd": usage["daily"]["cost_today"],
            "cost_total_usd": usage["cumulative"]["total_cost_usd"],
            "usage": usage,
            "is_running": self._is_running,
        }
