"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Config Parser
  Read and merge .inp and settings.yaml
═══════════════════════════════════════════
"""

import os
import configparser
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger("openclaw.config")


class ConfigParser:
    """
    Read configuration from two sources:
      1. settings.yaml  -> default values
      2. config.inp     -> user overrides

    The result is merged into one normalized configuration dictionary.
    """

    # Supported file types
    VALID_FILE_TYPES = {
        "pdf", "docx", "doc", "txt", "png", "jpg",
        "jpeg", "webp", "xlsx", "csv", "rtf", "odt"
    }

    # Image file types (for OCR routing)
    IMAGE_FILE_TYPES = {"png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"}

    def __init__(
        self,
        inp_path: Optional[str] = None,
        settings_path: Optional[str] = None,
    ):
        self.project_root = self._find_project_root()
        self.inp_path = inp_path
        self.settings_path = settings_path or os.path.join(
            self.project_root, "config", "settings.yaml"
        )

        # Final merged config
        self._config: Dict[str, Any] = {}

        # Load
        self._load_defaults()
        if self.inp_path:
            self._load_inp(self.inp_path)

        self._validate()
        logger.info("Config loaded successfully: project='%s', domain='%s'",
                     self.get("project.name"), self.get("project.domain"))

    # ─── Internal Loaders ────────────────────────────────────────────────

    def _find_project_root(self) -> str:
        """Find project root by looking for config/ directory."""
        # Production install path.
        if os.path.isdir("/opt/standalize-knowledge/config"):
            return "/opt/standalize-knowledge"
        if os.path.isdir("/opt/openclaw/config"):
            return "/opt/openclaw"
        # Relative path for local development.
        current = Path(__file__).resolve().parent.parent
        if (current / "config").is_dir():
            return str(current)
        # Fallback to the current working directory.
        return os.getcwd()

    def _load_defaults(self):
        """Load default settings from settings.yaml."""
        if not os.path.isfile(self.settings_path):
            logger.warning("settings.yaml not found at %s, using hardcoded defaults",
                           self.settings_path)
            self._config = self._hardcoded_defaults()
            return

        try:
            with open(self.settings_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict):
                self._config = data
                logger.debug("Loaded defaults from %s", self.settings_path)
            else:
                logger.warning("settings.yaml has invalid format, using hardcoded defaults")
                self._config = self._hardcoded_defaults()
        except Exception as e:
            logger.error("Failed to load settings.yaml: %s", e)
            self._config = self._hardcoded_defaults()

    def _load_inp(self, inp_path: str):
        """Load user config from .inp file and merge with defaults."""
        if not os.path.isfile(inp_path):
            logger.warning(".inp file not found at %s, using defaults only", inp_path)
            return

        parser = configparser.ConfigParser(
            interpolation=configparser.BasicInterpolation(),
            inline_comment_prefixes=("#",),
        )
        # Preserve case
        parser.optionxform = str

        try:
            parser.read(inp_path, encoding="utf-8")
        except configparser.Error as e:
            logger.error("Failed to parse .inp file: %s", e)
            return

        # Merge each section
        for section in parser.sections():
            if section not in self._config:
                self._config[section] = {}

            for key, value in parser.items(section):
                converted = self._convert_value(value)
                self._config[section][key] = converted
                logger.debug("Config override: [%s] %s = %s", section, key, converted)

        logger.info("Loaded user config from %s (%d sections)",
                     inp_path, len(parser.sections()))

    # ─── Value Conversion ────────────────────────────────────────────────

    @staticmethod
    def _convert_value(value: str) -> Any:
        """Convert string values from .inp to appropriate Python types."""
        value = value.strip()

        # Boolean
        if value.lower() in ("true", "yes", "on", "1"):
            return True
        if value.lower() in ("false", "no", "off", "0"):
            return False

        # Integer
        try:
            return int(value)
        except ValueError:
            pass

        # Float
        try:
            return float(value)
        except ValueError:
            pass

        # List (comma-separated)
        if "," in value:
            return [item.strip() for item in value.split(",") if item.strip()]

        return value

    # ─── Hardcoded Fallback ──────────────────────────────────────────────

    @staticmethod
    def _hardcoded_defaults() -> Dict[str, Any]:
        """Fallback defaults if settings.yaml is missing."""
        return {
            "project": {
                "name": "standalize_knowledge_dataset",
                "domain": "general",
                "language": "en",
                "description": "Dataset generated by the Standalize Knowledge Platform",
            },
            "gemini": {
                "model": "gemini-2.5-flash",
                "fallback_model": "gemini-1.5-flash",
                "temperature": 0.3,
                "max_output_tokens": 8192,
                "top_p": 0.95,
                "top_k": 40,
                "timeout": 120,
                "max_retries": 3,
                "retry_delay": 2.0,
                "retry_multiplier": 2.0,
                "retry_max_delay": 60.0,
            },
            "budget": {
                "daily_token_limit": 1000000,
                "daily_cost_limit_usd": 20.0,
                "alert_threshold": 0.8,
                "input_price_per_1m": 0.075,
                "output_price_per_1m": 0.30,
            },
            "processing": {
                "enable_clean": True,
                "enable_ocr": True,
                "enable_summarize": True,
                "enable_rewrite": True,
                "chunk_size": 512,
                "chunk_overlap": 50,
                "qa_pairs_per_doc": 5,
                "batch_size": 5,
                "api_delay": 1.0,
            },
            "input": {
                "file_types": ["pdf", "docx", "txt", "png", "jpg", "jpeg"],
                "max_file_size_mb": 50,
                "skip_empty_files": True,
                "recursive_scan": False,
            },
            "output": {
                "format": "jsonl",
                "include_metadata": True,
                "include_original": False,
                "compress": False,
                "filename_template": "dataset_{timestamp}",
            },
        }

    # ─── Validation ──────────────────────────────────────────────────────

    def _validate(self):
        """Validate critical config values."""
        errors = []

        # Validate model
        model = self.get("gemini.model", "gemini-2.0-flash")
        valid_models = [
            "gemini-2.5-flash", "gemini-2.5-pro",
            "gemini-2.0-flash", "gemini-2.0-flash-lite",
            "gemini-1.5-flash", "gemini-1.5-pro",
            "gemini-flash-latest",
        ]
        if model not in valid_models:
            errors.append(f"Invalid model '{model}'. Valid: {valid_models}")

        # Validate temperature
        temp = self.get("gemini.temperature", 0.3)
        if not (0.0 <= float(temp) <= 2.0):
            errors.append(f"Temperature {temp} out of range [0.0, 2.0]")

        # Validate budget
        token_limit = self.get("budget.daily_token_limit", 1000000)
        if int(token_limit) < 1000:
            errors.append(f"daily_token_limit {token_limit} is too low (min: 1000)")

        cost_limit = self.get("budget.daily_cost_limit_usd", 20.0)
        if float(cost_limit) < 0:
            errors.append(f"daily_cost_limit_usd cannot be negative")

        # Validate file types
        file_types = self.get("input.file_types", [])
        if isinstance(file_types, str):
            file_types = [file_types]
        for ft in file_types:
            if ft.lower() not in self.VALID_FILE_TYPES:
                logger.warning("Unknown file type: '%s'", ft)

        if errors:
            for err in errors:
                logger.error("Config validation error: %s", err)
            raise ValueError(f"Config validation failed: {'; '.join(errors)}")

    # ─── Public API ──────────────────────────────────────────────────────

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """
        Get a config value using dot notation.
        Example: config.get("gemini.model") → "gemini-2.0-flash"
        """
        keys = dotted_key.split(".")
        value = self._config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get an entire config section as dict."""
        return self._config.get(section, {})

    def get_file_types(self) -> List[str]:
        """Get list of accepted file extensions (lowercase, no dot)."""
        types = self.get("input.file_types", [])
        if isinstance(types, str):
            types = [t.strip() for t in types.split(",")]
        return [t.lower().strip(".") for t in types if t]

    def get_image_types(self) -> List[str]:
        """Get image file types (subset of file_types that need OCR)."""
        accepted = set(self.get_file_types())
        return list(accepted.intersection(self.IMAGE_FILE_TYPES))

    def is_image_type(self, extension: str) -> bool:
        """Check if a file extension is an image type."""
        return extension.lower().strip(".") in self.IMAGE_FILE_TYPES

    def is_stage_enabled(self, stage: str) -> bool:
        """Check if a processing stage is enabled."""
        key = f"processing.enable_{stage}"
        return bool(self.get(key, True))

    def get_prompts_dir(self) -> str:
        """Get the prompts directory path."""
        return os.path.join(self.project_root, "config", "prompts")

    def load_prompt(self, stage: str) -> str:
        """Load a prompt template file for a given stage."""
        prompt_file = os.path.join(self.get_prompts_dir(), f"{stage}.txt")
        if not os.path.isfile(prompt_file):
            logger.warning("Prompt file not found: %s", prompt_file)
            return ""
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read()

    @property
    def project_name(self) -> str:
        return self.get("project.name", "standalize_knowledge_dataset")

    @property
    def domain(self) -> str:
        return self.get("project.domain", "general")

    @property
    def language(self) -> str:
        return self.get("project.language", "en")

    @property
    def model(self) -> str:
        return self.get("gemini.model", "gemini-2.5-flash")

    def to_dict(self) -> Dict[str, Any]:
        """Export full config as dictionary."""
        return dict(self._config)

    def __repr__(self) -> str:
        return (
            f"<ConfigParser project='{self.project_name}' "
            f"domain='{self.domain}' model='{self.model}'>"
        )
