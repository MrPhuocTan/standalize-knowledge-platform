"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Base Processor
  Abstract base class for all processors
═══════════════════════════════════════════
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

logger = logging.getLogger("openclaw.processor")


class ProcessingResult:
    """
    Standardized result from any processing stage.
    """

    def __init__(
        self,
        stage: str,
        success: bool,
        text: str = "",
        data: Optional[Dict[str, Any]] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: Optional[str] = None,
        duration_seconds: float = 0.0,
    ):
        self.stage = stage
        self.success = success
        self.text = text
        self.data = data or {}
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.error = error
        self.duration_seconds = duration_seconds

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "success": self.success,
            "text": self.text,
            "data": self.data,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "error": self.error,
            "duration_seconds": round(self.duration_seconds, 2),
        }

    def __repr__(self) -> str:
        status = "✅" if self.success else "❌"
        return (
            f"<ProcessingResult {status} stage='{self.stage}' "
            f"tokens={self.total_tokens} "
            f"duration={self.duration_seconds:.1f}s>"
        )


class BaseProcessor(ABC):
    """
    Abstract base class for all processing stages.

    Every processor:
      1. Takes input text/image
      2. Builds a prompt from template
      3. Calls Gemini API via GeminiClient
      4. Records usage via TokenManager
      5. Returns ProcessingResult
    """

    # Override in subclass
    STAGE_NAME: str = "base"

    def __init__(
        self,
        gemini_client: "GeminiClient",
        token_manager: "TokenManager",
        config: "ConfigParser",
    ):
        """
        Args:
            gemini_client: Gemini API wrapper
            token_manager: Token tracking & budget
            config: Pipeline configuration
        """
        self.gemini = gemini_client
        self.tokens = token_manager
        self.config = config

        # Load prompt template
        self.prompt_template = config.load_prompt(self.STAGE_NAME)
        if not self.prompt_template:
            logger.warning(
                "No prompt template for stage '%s'. Using default.",
                self.STAGE_NAME,
            )
            self.prompt_template = self._default_prompt()

        # Common template variables
        self.domain = config.domain
        self.language = config.language

        logger.debug(
            "Processor '%s' initialized (prompt: %d chars)",
            self.STAGE_NAME, len(self.prompt_template),
        )

    @abstractmethod
    def _default_prompt(self) -> str:
        """Return a fallback prompt if template file is missing."""
        pass

    @abstractmethod
    def process(self, **kwargs) -> ProcessingResult:
        """
        Main processing method. Override in subclass.
        Must return a ProcessingResult.
        """
        pass

    def _build_prompt(self, **kwargs) -> str:
        """
        Build the final prompt from template + variables.
        Uses safe string formatting (ignores missing keys).
        """
        template = self.prompt_template
        variables = {
            "domain": self.domain,
            "language": self.language,
            "chunk_size": self.config.get("processing.chunk_size", 512),
            "qa_count": self.config.get("processing.qa_pairs_per_doc", 5),
        }
        variables.update(kwargs)

        # Safe format - replace what we can, leave rest unchanged
        for key, value in variables.items():
            placeholder = "{" + key + "}"
            if placeholder in template:
                template = template.replace(placeholder, str(value))

        return template

    def _check_budget(self, estimated_tokens: int) -> bool:
        """Check if budget allows this request."""
        result = self.tokens.check_budget(estimated_tokens)
        if not result["allowed"]:
            logger.warning(
                "Budget check failed for stage '%s': %s",
                self.STAGE_NAME, result["reason"],
            )
        return result["allowed"]

    def _make_result(
        self,
        success: bool,
        text: str = "",
        data: Optional[Dict] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: Optional[str] = None,
        duration: float = 0.0,
    ) -> ProcessingResult:
        """Create a ProcessingResult for this stage."""
        return ProcessingResult(
            stage=self.STAGE_NAME,
            success=success,
            text=text,
            data=data,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=error,
            duration_seconds=duration,
        )
