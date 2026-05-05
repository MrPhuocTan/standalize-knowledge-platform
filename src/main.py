"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - CLI Entry Point
  Usage: python src/main.py --input ./input --output ./output
═══════════════════════════════════════════
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

# Load .env
env_path = os.path.join(PROJECT_ROOT, ".env")
if os.path.isfile(env_path):
    load_dotenv(env_path)

from src.config_parser import ConfigParser
from src.pipeline.orchestrator import PipelineOrchestrator
from src.output.exporter import DatasetExporter


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Configure logging."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-7s] %(name)-25s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )

    # Suppress noisy loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)


def progress_callback(current: int, total: int, filename: str, status: str):
    """CLI progress display."""
    bar_len = 30
    filled = int(bar_len * current / max(total, 1))
    bar = "█" * filled + "░" * (bar_len - filled)
    pct = current / max(total, 1) * 100

    icon = {"processing": "⏳", "done": "✅", "error": "❌"}.get(status, "•")

    sys.stdout.write(
        f"\r  {icon} [{bar}] {current}/{total} ({pct:.0f}%) │ {filename:<40s}"
    )
    sys.stdout.flush()

    if status in ("done", "error") and current == total:
        sys.stdout.write("\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Standalize Knowledge Platform CLI - document-to-dataset pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py --input ./input --output ./output
  python src/main.py --input ./data --config ./data/config.inp
  python src/main.py --input ./docs --output ./datasets --log-level DEBUG
        """,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input directory containing files to process",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--config", "-c",
        default=None,
        help="Path to .inp config file (default: auto-detect in input dir)",
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        default=os.getenv("LOG_FILE", None),
        help="Log file path",
    )

    args = parser.parse_args()

    # ── Setup ──
    log_file = args.log_file or os.path.join(PROJECT_ROOT, "logs", "standalize-knowledge.log")
    setup_logging(args.log_level, log_file)

    logger = logging.getLogger("openclaw.main")

    print()
    print("╔═══════════════════════════════════════════════════════╗")
    print("║   Standalize Knowledge Platform - Dataset Engine      ║")
    print("║              Powered by the Gemini API                ║")
    print("╚═══════════════════════════════════════════════════════╝")
    print()

    # ── Validate Input ──
    input_dir = os.path.abspath(args.input)
    if not os.path.isdir(input_dir):
        print(f"  ❌ Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir = os.path.abspath(args.output) if args.output else os.path.join(PROJECT_ROOT, "output")
    os.makedirs(output_dir, exist_ok=True)

    # ── Find Config ──
    config_path = args.config
    if not config_path:
        # Auto-detect in input dir
        for candidate in ["config.inp", "standalize-knowledge.inp", "pipeline.inp"]:
            p = os.path.join(input_dir, candidate)
            if os.path.isfile(p):
                config_path = p
                break

    # ── Load Config ──
    try:
        config = ConfigParser(
            inp_path=config_path,
            settings_path=os.path.join(PROJECT_ROOT, "config", "settings.yaml"),
        )
    except Exception as e:
        print(f"  ❌ Config error: {e}")
        sys.exit(1)

    print(f"  📂 Input:   {input_dir}")
    print(f"  📊 Output:  {output_dir}")
    print(f"  ⚙️  Config:  {config_path or 'defaults'}")
    print(f"  🤖 Model:   {config.model}")
    print(f"  🌐 Domain:  {config.domain}")
    print(f"  🗣️  Lang:    {config.language}")
    print()

    # ── Check API Key ──
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        print("  ❌ GEMINI_API_KEY not set!")
        print(f"     Edit: {os.path.join(PROJECT_ROOT, '.env')}")
        print("     Get key: https://aistudio.google.com/apikey")
        sys.exit(1)

    print(f"  🔑 API Key: ...{api_key[-8:]}")
    print()

    # ── Run Pipeline ──
    try:
        print("  🚀 Starting pipeline...")
        print()

        pipeline = PipelineOrchestrator(config)
        results = pipeline.run(
            input_dir=input_dir,
            progress_callback=progress_callback,
        )

        print()

        if not results:
            print("  ⚠️  No files were processed.")
            sys.exit(0)

        # ── Export ──
        print("  📦 Exporting dataset...")

        exporter = DatasetExporter(config)
        records = pipeline.get_output_records()

        export_result = exporter.export(
            records=records,
            output_dir=output_dir,
        )

        # Export log
        summary = pipeline.get_summary()
        exporter.export_log(summary, output_dir)

        # ── Summary ──
        print()
        print("  ═══════════════════════════════════════════════════")
        print("  ✅ PIPELINE COMPLETE")
        print("  ═══════════════════════════════════════════════════")
        print(f"  📄 Files processed:  {summary['files_success']}/{summary['files_total']}")
        print(f"  🧩 Total tokens:     {summary['total_tokens']:,}")
        print(f"  💰 Cost today:       ${summary['cost_today_usd']:.4f}")
        print(f"  📊 Output:           {export_result['path']}")
        print(f"  📏 Output size:      {export_result['file_size_bytes']/1024:.1f} KB")
        print(f"  📝 Records:          {export_result['records_count']}")
        print("  ═══════════════════════════════════════════════════")
        print()

    except KeyboardInterrupt:
        print("\n\n  ⏹ Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error("Pipeline failed: %s", str(e), exc_info=True)
        print(f"\n  ❌ Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
