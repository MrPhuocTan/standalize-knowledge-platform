"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Token Manager
  Budget tracking, cost control, alerts
═══════════════════════════════════════════
"""

import json
import logging
import os
import threading
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("openclaw.tokens")


class BudgetExceededError(Exception):
    """Raised when daily budget is exceeded."""
    pass


class TokenManager:
    """
    Tracks token usage, enforces budget limits, provides cost estimates.

    Features:
      ✅ Real-time token counting
      ✅ Daily budget limits (tokens + USD)
      ✅ Cost estimation
      ✅ Alert thresholds
      ✅ Persistent state (survives restarts)
      ✅ Thread-safe
    """

    # Gemini pricing per 1M tokens (default, can be overridden)
    DEFAULT_INPUT_PRICE_PER_1M = 0.075   # \$0.075 per 1M input tokens
    DEFAULT_OUTPUT_PRICE_PER_1M = 0.30    # \$0.30 per 1M output tokens

    def __init__(self, config: "ConfigParser", data_dir: Optional[str] = None):
        """
        Initialize Token Manager.

        Args:
            config: ConfigParser instance with budget settings
            data_dir: Directory to store usage state file
        """
        self.config = config
        self._lock = threading.Lock()

        # Budget limits from config
        self.daily_token_limit = int(
            config.get("budget.daily_token_limit", 1000000)
        )
        self.daily_cost_limit = float(
            config.get("budget.daily_cost_limit_usd", 20.0)
        )
        self.alert_threshold = float(
            config.get("budget.alert_threshold", 0.8)
        )

        # Pricing
        self.input_price_per_1m = float(
            config.get("budget.input_price_per_1m", self.DEFAULT_INPUT_PRICE_PER_1M)
        )
        self.output_price_per_1m = float(
            config.get("budget.output_price_per_1m", self.DEFAULT_OUTPUT_PRICE_PER_1M)
        )

        # State file for persistence
        if data_dir:
            self._state_dir = data_dir
        else:
            project_root = getattr(config, "project_root", "/opt/standalize-knowledge")
            self._state_dir = os.path.join(project_root, "data")
        os.makedirs(self._state_dir, exist_ok=True)
        self._state_file = os.path.join(self._state_dir, "token_usage.json")

        # Current state
        self._state: Dict[str, Any] = {
            "date": str(date.today()),
            "input_tokens_today": 0,
            "output_tokens_today": 0,
            "total_tokens_today": 0,
            "cost_usd_today": 0.0,
            "files_processed_today": 0,
            "requests_today": 0,
            # Cumulative (all-time)
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "total_files_processed": 0,
            "total_requests": 0,
            # History
            "daily_history": [],
        }

        # Load previous state
        self._load_state()

        # Check if it's a new day
        self._check_day_rollover()

        logger.info(
            "TokenManager initialized: daily_limit=%d tokens, cost_limit=$%.2f",
            self.daily_token_limit, self.daily_cost_limit,
        )

    # ─── State Persistence ───────────────────────────────────────────────

    def _load_state(self):
        """Load state from disk."""
        if os.path.isfile(self._state_file):
            try:
                with open(self._state_file, "r") as f:
                    saved = json.load(f)
                self._state.update(saved)
                logger.debug("Loaded token state from %s", self._state_file)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("Failed to load token state: %s", e)

    def _save_state(self):
        """Save state to disk (called after every update)."""
        try:
            with open(self._state_file, "w") as f:
                json.dump(self._state, f, indent=2, default=str)
        except IOError as e:
            logger.error("Failed to save token state: %s", e)

    def _check_day_rollover(self):
        """Reset daily counters if it's a new day."""
        today = str(date.today())
        if self._state["date"] != today:
            # Archive yesterday's data
            yesterday_data = {
                "date": self._state["date"],
                "input_tokens": self._state["input_tokens_today"],
                "output_tokens": self._state["output_tokens_today"],
                "cost_usd": self._state["cost_usd_today"],
                "files_processed": self._state["files_processed_today"],
                "requests": self._state["requests_today"],
            }

            # Keep last 30 days of history
            history = self._state.get("daily_history", [])
            history.append(yesterday_data)
            if len(history) > 30:
                history = history[-30:]

            # Reset daily counters
            self._state["date"] = today
            self._state["input_tokens_today"] = 0
            self._state["output_tokens_today"] = 0
            self._state["total_tokens_today"] = 0
            self._state["cost_usd_today"] = 0.0
            self._state["files_processed_today"] = 0
            self._state["requests_today"] = 0
            self._state["daily_history"] = history

            self._save_state()
            logger.info("New day detected. Daily counters reset.")

    # ─── Budget Checking ─────────────────────────────────────────────────

    def check_budget(self, estimated_tokens: int = 0) -> Dict[str, Any]:
        """
        Check if we have budget to proceed.

        Args:
            estimated_tokens: Estimated tokens for next request

        Returns:
            Dict with: allowed (bool), reason (str), usage (dict)
        """
        with self._lock:
            self._check_day_rollover()

            current_tokens = self._state["total_tokens_today"]
            projected = current_tokens + estimated_tokens
            current_cost = self._state["cost_usd_today"]

            # Check token limit
            if projected > self.daily_token_limit:
                return {
                    "allowed": False,
                    "reason": (
                        f"Token limit exceeded: {current_tokens:,} + "
                        f"{estimated_tokens:,} > {self.daily_token_limit:,}"
                    ),
                    "usage": self._get_usage_dict(),
                }

            # Check cost limit
            if current_cost >= self.daily_cost_limit:
                return {
                    "allowed": False,
                    "reason": (
                        f"Cost limit exceeded: ${current_cost:.4f} >= "
                        f"${self.daily_cost_limit:.2f}"
                    ),
                    "usage": self._get_usage_dict(),
                }

            # Check alert threshold
            token_pct = current_tokens / max(self.daily_token_limit, 1)
            cost_pct = current_cost / max(self.daily_cost_limit, 0.01)

            if max(token_pct, cost_pct) >= self.alert_threshold:
                logger.warning(
                    "⚠️  Budget alert: tokens=%.1f%%, cost=%.1f%% of daily limit",
                    token_pct * 100, cost_pct * 100,
                )

            return {
                "allowed": True,
                "reason": "OK",
                "usage": self._get_usage_dict(),
            }

    def can_proceed(self, estimated_tokens: int = 0) -> bool:
        """Simple boolean check if budget allows proceeding."""
        result = self.check_budget(estimated_tokens)
        return result["allowed"]

    # ─── Recording Usage ─────────────────────────────────────────────────

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        is_new_file: bool = False,
    ):
        """
        Record token usage after an API call.

        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens used
            is_new_file: True if this completes a new file
        """
        with self._lock:
            total = input_tokens + output_tokens
            cost = self._calculate_cost(input_tokens, output_tokens)

            # Update daily
            self._state["input_tokens_today"] += input_tokens
            self._state["output_tokens_today"] += output_tokens
            self._state["total_tokens_today"] += total
            self._state["cost_usd_today"] += cost
            self._state["requests_today"] += 1

            # Update cumulative
            self._state["total_input_tokens"] += input_tokens
            self._state["total_output_tokens"] += output_tokens
            self._state["total_cost_usd"] += cost
            self._state["total_requests"] += 1

            if is_new_file:
                self._state["files_processed_today"] += 1
                self._state["total_files_processed"] += 1

            # Save to disk
            self._save_state()

            # Log
            token_pct = (
                self._state["total_tokens_today"] /
                max(self.daily_token_limit, 1) * 100
            )
            logger.debug(
                "Usage recorded: +%d tokens ($%.4f) | Daily: %d/%d (%.1f%%)",
                total, cost,
                self._state["total_tokens_today"],
                self.daily_token_limit,
                token_pct,
            )

    # ─── Cost Calculation ────────────────────────────────────────────────

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost in USD for given token counts."""
        input_cost = (input_tokens / 1_000_000) * self.input_price_per_1m
        output_cost = (output_tokens / 1_000_000) * self.output_price_per_1m
        return input_cost + output_cost

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Public cost estimation."""
        return self._calculate_cost(input_tokens, output_tokens)

    # ─── Usage Reporting ─────────────────────────────────────────────────

    def _get_usage_dict(self) -> Dict[str, Any]:
        """Get current usage as dictionary."""
        daily_total = self._state["total_tokens_today"]
        return {
            "date": self._state["date"],
            "tokens_today": daily_total,
            "tokens_limit": self.daily_token_limit,
            "tokens_pct": daily_total / max(self.daily_token_limit, 1) * 100,
            "cost_today": round(self._state["cost_usd_today"], 4),
            "cost_limit": self.daily_cost_limit,
            "cost_pct": (
                self._state["cost_usd_today"] /
                max(self.daily_cost_limit, 0.01) * 100
            ),
            "files_today": self._state["files_processed_today"],
            "requests_today": self._state["requests_today"],
            "input_tokens_today": self._state["input_tokens_today"],
            "output_tokens_today": self._state["output_tokens_today"],
        }

    def get_usage_report(self) -> Dict[str, Any]:
        """Get full usage report."""
        with self._lock:
            self._check_day_rollover()
            return {
                "daily": self._get_usage_dict(),
                "cumulative": {
                    "total_input_tokens": self._state["total_input_tokens"],
                    "total_output_tokens": self._state["total_output_tokens"],
                    "total_cost_usd": round(self._state["total_cost_usd"], 4),
                    "total_files_processed": self._state["total_files_processed"],
                    "total_requests": self._state["total_requests"],
                    "avg_tokens_per_file": (
                        (self._state["total_input_tokens"] +
                         self._state["total_output_tokens"]) /
                        max(self._state["total_files_processed"], 1)
                    ),
                },
                "budget": {
                    "daily_token_limit": self.daily_token_limit,
                    "daily_cost_limit_usd": self.daily_cost_limit,
                    "alert_threshold": self.alert_threshold,
                    "input_price_per_1m": self.input_price_per_1m,
                    "output_price_per_1m": self.output_price_per_1m,
                },
                "history": self._state.get("daily_history", [])[-7:],
            }

    def get_remaining(self) -> Dict[str, Any]:
        """Get remaining budget for today."""
        with self._lock:
            return {
                "tokens_remaining": max(
                    0,
                    self.daily_token_limit - self._state["total_tokens_today"],
                ),
                "cost_remaining_usd": max(
                    0.0,
                    self.daily_cost_limit - self._state["cost_usd_today"],
                ),
            }

    def reset_daily(self):
        """Manually reset daily counters (admin function)."""
        with self._lock:
            self._state["input_tokens_today"] = 0
            self._state["output_tokens_today"] = 0
            self._state["total_tokens_today"] = 0
            self._state["cost_usd_today"] = 0.0
            self._state["files_processed_today"] = 0
            self._state["requests_today"] = 0
            self._state["date"] = str(date.today())
            self._save_state()
            logger.info("Daily counters manually reset")

    def __repr__(self) -> str:
        usage = self._get_usage_dict()
        return (
            f"<TokenManager tokens={usage['tokens_today']:,}/"
            f"{self.daily_token_limit:,} "
            f"cost=${usage['cost_today']:.4f}/"
            f"${self.daily_cost_limit:.2f}>"
        )
