"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Gemini API Client
  Single AI provider: Gemini API
  Handles text generation + vision (OCR)
═══════════════════════════════════════════
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Union

import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

logger = logging.getLogger("openclaw.gemini")


class GeminiAPIError(Exception):
    """Custom exception for Gemini API errors."""

    def __init__(self, message: str, status_code: int = 0, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class GeminiClient:
    """
    Wrapper around the Gemini API.

    Capabilities:
      ✅ Text generation  → Clean, Summarize, Rewrite
      ✅ Vision (OCR)     → Extract text from images
      ✅ JSON Mode        → Structured output
      ✅ Retry logic      → Exponential backoff
    """

    # Safety settings: allow all content for data processing
    SAFETY_SETTINGS = {
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
    }

    def __init__(self, config: "ConfigParser"):
        """
        Initialize Gemini client.

        Args:
            config: ConfigParser instance with API settings
        """
        self.config = config

        # Get API key
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key or self.api_key == "YOUR_GEMINI_API_KEY_HERE":
            raise ValueError(
                "GEMINI_API_KEY not set! Edit .env file with your API key. "
                "Get one at: https://aistudio.google.com/apikey"
            )

        # Configure API
        genai.configure(api_key=self.api_key)

        # Model settings
        self.model_name = config.get("gemini.model", "gemini-2.0-flash")
        self.fallback_model = config.get("gemini.fallback_model", "gemini-1.5-flash")
        self.temperature = float(config.get("gemini.temperature", 0.3))
        self.max_output_tokens = int(config.get("gemini.max_output_tokens", 8192))
        self.top_p = float(config.get("gemini.top_p", 0.95))
        self.top_k = int(config.get("gemini.top_k", 40))
        self.timeout = int(config.get("gemini.timeout", 120))

        # Retry settings
        self.max_retries = int(config.get("gemini.max_retries", 3))
        self.retry_delay = float(config.get("gemini.retry_delay", 2.0))
        self.retry_multiplier = float(config.get("gemini.retry_multiplier", 2.0))
        self.retry_max_delay = float(config.get("gemini.retry_max_delay", 60.0))

        # API delay between calls
        self.api_delay = float(config.get("processing.api_delay", 1.0))
        self._last_call_time = 0.0

        # Generation config
        self._gen_config = genai.types.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            top_p=self.top_p,
            top_k=self.top_k,
        )

        self._gen_config_json = genai.types.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            top_p=self.top_p,
            top_k=self.top_k,
            response_mime_type="application/json",
        )

        # Init model
        self._model = genai.GenerativeModel(
            model_name=self.model_name,
            safety_settings=self.SAFETY_SETTINGS,
        )

        self._fallback_model = None

        # Stats
        self._total_requests = 0
        self._total_errors = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

        logger.info(
            "GeminiClient initialized: model=%s, temp=%.1f, max_tokens=%d",
            self.model_name, self.temperature, self.max_output_tokens,
        )

    # ─── Rate Limiting ───────────────────────────────────────────────────

    def _wait_for_rate_limit(self):
        """Ensure minimum delay between API calls."""
        if self.api_delay > 0:
            elapsed = time.time() - self._last_call_time
            if elapsed < self.api_delay:
                wait_time = self.api_delay - elapsed
                logger.debug("Rate limit: waiting %.2fs", wait_time)
                time.sleep(wait_time)

    def _record_call(self):
        """Record the timestamp of the API call."""
        self._last_call_time = time.time()

    # ─── Core API Calls ──────────────────────────────────────────────────

    def generate_text(
        self,
        prompt: str,
        json_mode: bool = False,
        use_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate text using Gemini API.

        Args:
            prompt: The prompt text
            json_mode: If True, expect JSON output
            use_fallback: If True, use fallback model

        Returns:
            Dict with keys: text, input_tokens, output_tokens, model
        """
        return self._call_with_retry(
            prompt=prompt,
            image_data=None,
            json_mode=json_mode,
            use_fallback=use_fallback,
        )

    def generate_with_image(
        self,
        prompt: str,
        image_data: bytes,
        mime_type: str = "image/png",
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate text from image using Gemini Vision.

        Args:
            prompt: The prompt text
            image_data: Raw image bytes
            mime_type: Image MIME type
            json_mode: If True, expect JSON output

        Returns:
            Dict with keys: text, input_tokens, output_tokens, model
        """
        image_part = {
            "mime_type": mime_type,
            "data": image_data,
        }
        return self._call_with_retry(
            prompt=prompt,
            image_data=image_part,
            json_mode=json_mode,
        )

    def _call_with_retry(
        self,
        prompt: str,
        image_data: Optional[Dict] = None,
        json_mode: bool = False,
        use_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Call Gemini API with retry logic.

        Handles:
          - Rate limiting (429) → exponential backoff
          - Server errors (5xx) → retry up to max_retries
          - Invalid requests → log and raise
          - Fallback model on persistent failure
        """
        last_exception = None

        for attempt in range(self.max_retries + 1):
            try:
                self._wait_for_rate_limit()

                # Choose model
                if use_fallback and attempt >= 1:
                    model = self._get_fallback_model()
                    model_name = self.fallback_model
                else:
                    model = self._model
                    model_name = self.model_name

                # Build content
                content = self._build_content(prompt, image_data)

                # Choose generation config
                gen_config = self._gen_config_json if json_mode else self._gen_config

                # Call API
                response = model.generate_content(
                    content,
                    generation_config=gen_config,
                    safety_settings=self.SAFETY_SETTINGS,
                    request_options={"timeout": self.timeout},
                )

                self._record_call()
                self._total_requests += 1

                # Extract response
                result = self._parse_response(response, model_name)

                # Track tokens
                self._total_input_tokens += result.get("input_tokens", 0)
                self._total_output_tokens += result.get("output_tokens", 0)

                return result

            except Exception as e:
                last_exception = e
                self._total_errors += 1

                error_str = str(e).lower()

                # Rate limit - wait longer
                if "429" in str(e) or "resource exhausted" in error_str:
                    wait_time = self.retry_delay * (self.retry_multiplier ** attempt)
                    wait_time = min(wait_time, self.retry_max_delay)
                    logger.warning(
                        "Rate limited (attempt %d/%d). Waiting %.1fs...",
                        attempt + 1, self.max_retries + 1, wait_time,
                    )
                    time.sleep(wait_time)
                    continue

                # Server error - retry
                elif "500" in str(e) or "503" in str(e) or "internal" in error_str:
                    wait_time = self.retry_delay * (self.retry_multiplier ** attempt)
                    logger.warning(
                        "Server error (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt + 1, self.max_retries + 1, str(e)[:100], wait_time,
                    )
                    time.sleep(wait_time)
                    continue

                # Safety block - try with different settings
                elif "blocked" in error_str or "safety" in error_str:
                    logger.warning("Content blocked by safety filter: %s", str(e)[:200])
                    if attempt < self.max_retries:
                        continue
                    return {
                        "text": "[CONTENT_BLOCKED]",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "model": model_name if 'model_name' in dir() else self.model_name,
                        "error": "Content blocked by safety filter",
                    }

                # Other errors - don't retry
                else:
                    logger.error("API error (non-retryable): %s", str(e))
                    raise GeminiAPIError(
                        f"Gemini API error: {str(e)}",
                        retryable=False,
                    )

        # All retries exhausted - try fallback model
        if not use_fallback and self.fallback_model != self.model_name:
            logger.warning(
                "Primary model failed after %d attempts. Trying fallback: %s",
                self.max_retries + 1, self.fallback_model,
            )
            return self._call_with_retry(
                prompt=prompt,
                image_data=image_data,
                json_mode=json_mode,
                use_fallback=True,
            )

        raise GeminiAPIError(
            f"All retries exhausted. Last error: {last_exception}",
            retryable=False,
        )

    # ─── Helpers ─────────────────────────────────────────────────────────

    def _build_content(
        self,
        prompt: str,
        image_data: Optional[Dict] = None,
    ) -> List[Any]:
        """Build content list for API call."""
        if image_data:
            return [prompt, image_data]
        return [prompt]

    def _get_fallback_model(self) -> genai.GenerativeModel:
        """Get or create fallback model."""
        if self._fallback_model is None:
            self._fallback_model = genai.GenerativeModel(
                model_name=self.fallback_model,
                safety_settings=self.SAFETY_SETTINGS,
            )
        return self._fallback_model

    def _parse_response(
        self,
        response: Any,
        model_name: str,
    ) -> Dict[str, Any]:
        """Parse Gemini API response into standardized dict."""
        # Extract text
        try:
            text = response.text
        except ValueError:
            # Sometimes response.text raises if blocked
            if response.candidates and response.candidates[0].content.parts:
                text = response.candidates[0].content.parts[0].text
            else:
                text = "[NO_CONTENT]"
                logger.warning("Empty response from Gemini")

        # Extract token counts
        input_tokens = 0
        output_tokens = 0

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            input_tokens = getattr(um, "prompt_token_count", 0) or 0
            output_tokens = getattr(um, "candidates_token_count", 0) or 0

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model": model_name,
        }

    def parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse JSON from Gemini response text.
        Handles markdown code blocks and malformed JSON.
        """
        text = response_text.strip()

        # Remove markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse JSON response: %s", str(e)[:100])

            # Try to find JSON in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass

            # Try array
            start = text.find("[")
            end = text.rfind("]") + 1
            if start >= 0 and end > start:
                try:
                    return {"data": json.loads(text[start:end])}
                except json.JSONDecodeError:
                    pass

            logger.error("Could not extract valid JSON from response")
            return {"raw_text": response_text, "parse_error": True}

    # ─── Stats ───────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "model": self.model_name,
            "fallback_model": self.fallback_model,
            "total_requests": self._total_requests,
            "total_errors": self._total_errors,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "error_rate": (
                self._total_errors / max(self._total_requests, 1)
            ),
        }

    def estimate_tokens(self, text: str) -> int:
        """
        Rough estimation of token count.
        Gemini uses ~4 chars per token for English, ~2-3 for Vietnamese.
        """
        if not text:
            return 0
        # Conservative estimate
        char_count = len(text)
        # Vietnamese text tends to be more chars per token
        avg_chars_per_token = 3.0
        return int(char_count / avg_chars_per_token)

    def __repr__(self) -> str:
        return (
            f"<GeminiClient model='{self.model_name}' "
            f"requests={self._total_requests} "
            f"tokens_in={self._total_input_tokens} "
            f"tokens_out={self._total_output_tokens}>"
        )
