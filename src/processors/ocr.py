"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Stage 2: OCR
  Extract text from images using Gemini Vision
═══════════════════════════════════════════
"""

import base64
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Optional, Tuple

from .base import BaseProcessor, ProcessingResult

logger = logging.getLogger("openclaw.processor.ocr")


class OCRProcessor(BaseProcessor):
    """
    Stage 2: Optical Character Recognition via Gemini Vision.

    Handles:
      - PNG, JPG, JPEG, WEBP, BMP, TIFF images
      - Scanned PDF pages (converted to images)
      - Tables, forms, handwriting detection
      - Multi-column layouts
    """

    STAGE_NAME = "ocr"

    # Supported image MIME types for Gemini Vision
    SUPPORTED_MIME_TYPES = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".gif": "image/gif",
    }

    # Max image size for API (20MB for Gemini)
    MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20MB

    def _default_prompt(self) -> str:
        return (
            "Extract ALL text from this image. Maintain structure "
            "(paragraphs, lists, tables). Use markdown for tables. "
            "Mark unclear text as [UNCLEAR: best guess]. "
            "Domain: {domain}. Language: {language}.\n\n"
            "Return ONLY the extracted text."
        )

    def process(
        self,
        image_path: Optional[str] = None,
        image_data: Optional[bytes] = None,
        mime_type: Optional[str] = None,
        filename: str = "unknown",
    ) -> ProcessingResult:
        """
        Extract text from an image.

        Args:
            image_path: Path to image file (alternative to image_data)
            image_data: Raw image bytes (alternative to image_path)
            mime_type: Image MIME type (auto-detected if not provided)
            filename: Source filename for logging

        Returns:
            ProcessingResult with extracted text
        """
        start_time = time.time()
        logger.info("📷 OCR processing: %s", filename)

        try:
            # ── Step 1: Get image data ──
            img_data, img_mime = self._prepare_image(
                image_path, image_data, mime_type
            )

            if not img_data:
                return self._make_result(
                    success=False,
                    error="Could not load image data",
                    duration=time.time() - start_time,
                )

            # ── Step 2: Validate ──
            if len(img_data) > self.MAX_IMAGE_SIZE:
                return self._make_result(
                    success=False,
                    error=f"Image too large: {len(img_data)/1024/1024:.1f}MB "
                          f"(max: {self.MAX_IMAGE_SIZE/1024/1024:.0f}MB)",
                    duration=time.time() - start_time,
                )

            # ── Step 3: Budget check ──
            # Images use more tokens (estimated ~1000 tokens per image)
            estimated_tokens = 1500
            if not self._check_budget(estimated_tokens):
                return self._make_result(
                    success=False,
                    error="Budget exceeded - OCR skipped",
                    duration=time.time() - start_time,
                )

            # ── Step 4: Call Gemini Vision ──
            prompt = self._build_prompt()

            response = self.gemini.generate_with_image(
                prompt=prompt,
                image_data=img_data,
                mime_type=img_mime,
                json_mode=False,
            )

            # Record usage
            self.tokens.record_usage(
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
            )

            extracted_text = response.get("text", "").strip()

            # ── Step 5: Validate result ──
            if not extracted_text:
                logger.warning("OCR returned empty text for %s", filename)
                return self._make_result(
                    success=False,
                    error="OCR returned empty text - image may contain no text",
                    duration=time.time() - start_time,
                )

            if extracted_text == "[NO_CONTENT]":
                return self._make_result(
                    success=False,
                    error="No content extracted from image",
                    duration=time.time() - start_time,
                )

            duration = time.time() - start_time
            logger.info(
                "✅ OCR done: %s | %d chars extracted | %d tokens | %.1fs",
                filename, len(extracted_text),
                response.get("input_tokens", 0) + response.get("output_tokens", 0),
                duration,
            )

            return self._make_result(
                success=True,
                text=extracted_text,
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
                duration=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error("❌ OCR failed for %s: %s", filename, str(e))
            return self._make_result(
                success=False,
                error=str(e),
                duration=duration,
            )

    # ─── PDF Page OCR ────────────────────────────────────────────────────

    def process_pdf_pages(
        self,
        images: list,
        filename: str = "unknown.pdf",
    ) -> ProcessingResult:
        """
        OCR multiple pages from a PDF (pre-converted to images).

        Args:
            images: List of (image_bytes, mime_type) tuples
            filename: Source PDF filename

        Returns:
            ProcessingResult with combined text from all pages
        """
        start_time = time.time()
        total_input_tokens = 0
        total_output_tokens = 0
        all_text = []

        logger.info("📄 OCR PDF: %s (%d pages)", filename, len(images))

        for i, (img_data, img_mime) in enumerate(images):
            page_num = i + 1
            logger.debug("  OCR page %d/%d...", page_num, len(images))

            result = self.process(
                image_data=img_data,
                mime_type=img_mime,
                filename=f"{filename} (page {page_num})",
            )

            if result.success and result.text:
                page_header = f"\n--- Page {page_num} ---\n"
                all_text.append(page_header + result.text)
                total_input_tokens += result.input_tokens
                total_output_tokens += result.output_tokens
            else:
                all_text.append(f"\n--- Page {page_num} [OCR FAILED] ---\n")
                logger.warning(
                    "OCR failed for page %d of %s: %s",
                    page_num, filename, result.error,
                )

        combined_text = "\n".join(all_text).strip()
        duration = time.time() - start_time

        logger.info(
            "✅ PDF OCR done: %s | %d pages | %d chars | %.1fs",
            filename, len(images), len(combined_text), duration,
        )

        return self._make_result(
            success=bool(combined_text),
            text=combined_text,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            duration=duration,
        )

    # ─── Image Preparation ───────────────────────────────────────────────

    def _prepare_image(
        self,
        image_path: Optional[str],
        image_data: Optional[bytes],
        mime_type: Optional[str],
    ) -> Tuple[Optional[bytes], str]:
        """
        Prepare image data for API call.

        Returns:
            Tuple of (image_bytes, mime_type)
        """
        # If raw bytes provided
        if image_data:
            if not mime_type:
                mime_type = "image/png"  # default
            return image_data, mime_type

        # If file path provided
        if image_path and os.path.isfile(image_path):
            ext = Path(image_path).suffix.lower()
            detected_mime = self.SUPPORTED_MIME_TYPES.get(ext)

            if not detected_mime:
                # Try mimetypes module
                detected_mime, _ = mimetypes.guess_type(image_path)
                if not detected_mime or not detected_mime.startswith("image/"):
                    logger.error("Unsupported image type: %s", ext)
                    return None, ""

            try:
                with open(image_path, "rb") as f:
                    data = f.read()
                return data, mime_type or detected_mime
            except IOError as e:
                logger.error("Failed to read image %s: %s", image_path, e)
                return None, ""

        logger.error("No image data or valid path provided")
        return None, ""

    @classmethod
    def is_supported_image(cls, filepath: str) -> bool:
        """Check if a file is a supported image type."""
        ext = Path(filepath).suffix.lower()
        return ext in cls.SUPPORTED_MIME_TYPES

    @classmethod
    def get_mime_type(cls, filepath: str) -> Optional[str]:
        """Get MIME type for an image file."""
        ext = Path(filepath).suffix.lower()
        return cls.SUPPORTED_MIME_TYPES.get(ext)
