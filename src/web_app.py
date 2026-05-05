"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - Web Application
  Flask-based UI on port 8266
  Upload files, run pipeline, download results
═══════════════════════════════════════════
"""

import json
import logging
import os
import shutil
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

env_path = os.path.join(PROJECT_ROOT, ".env")
if os.path.isfile(env_path):
    load_dotenv(env_path)

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file,
)
from flask_cors import CORS

from src.config_parser import ConfigParser
from src.pipeline.orchestrator import PipelineOrchestrator
from src.output.exporter import DatasetExporter

# ─── Logging Setup ───────────────────────────────────────────────────────────

log_dir = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)-7s] %(name)-25s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            os.path.join(log_dir, "standalize-knowledge.log"), encoding="utf-8"
        ),
    ],
)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)
logging.getLogger("werkzeug").setLevel(logging.WARNING)

logger = logging.getLogger("openclaw.web")

# ─── Flask App ────────────────────────────────────────────────────────────────

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_ROOT, "templates"),
    static_folder=os.path.join(PROJECT_ROOT, "static"),
)
app.secret_key = os.getenv("WEB_SECRET_KEY", "standalize-knowledge-" + uuid.uuid4().hex[:8])
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB max upload

CORS(app)

# ─── Directories ──────────────────────────────────────────────────────────────

UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

for d in [UPLOAD_DIR, INPUT_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Global State ─────────────────────────────────────────────────────────────

pipeline_state = {
    "is_running": False,
    "current_file": "",
    "current_index": 0,
    "total_files": 0,
    "status": "idle",  # idle, running, completed, error
    "progress_pct": 0,
    "started_at": None,
    "completed_at": None,
    "summary": None,
    "export_result": None,
    "error": None,
    "log_lines": [],
}

pipeline_lock = threading.Lock()


def update_state(**kwargs):
    """Thread-safe state update."""
    with pipeline_lock:
        pipeline_state.update(kwargs)


def add_log(message: str):
    """Add a log line to state."""
    with pipeline_lock:
        timestamp = datetime.now().strftime("%H:%M:%S")
        pipeline_state["log_lines"].append(f"[{timestamp}] {message}")
        # Keep last 200 lines
        if len(pipeline_state["log_lines"]) > 200:
            pipeline_state["log_lines"] = pipeline_state["log_lines"][-200:]


# ─── Pipeline Runner (Background Thread) ─────────────────────────────────────

def run_pipeline_thread(input_dir: str, config_path: str = None):
    """Run pipeline in background thread."""
    try:
        update_state(
            is_running=True,
            status="running",
            current_file="",
            current_index=0,
            total_files=0,
            progress_pct=0,
            started_at=datetime.now().isoformat(),
            completed_at=None,
            summary=None,
            export_result=None,
            error=None,
            log_lines=[],
        )
        add_log("🚀 Pipeline starting...")

        # Load config
        add_log("📋 Loading configuration...")
        config = ConfigParser(
            inp_path=config_path,
            settings_path=os.path.join(PROJECT_ROOT, "config", "settings.yaml"),
        )
        add_log(f"  Model: {config.model}")
        add_log(f"  Domain: {config.domain}")
        add_log(f"  Language: {config.language}")

        # Progress callback
        def progress_cb(current, total, filename, status):
            pct = int(current / max(total, 1) * 100)
            update_state(
                current_file=filename,
                current_index=current,
                total_files=total,
                progress_pct=pct,
            )
            icon = {"processing": "⏳", "done": "✅", "error": "❌"}.get(status, "•")
            add_log(f"{icon} [{current}/{total}] {filename} → {status}")

        # Run
        add_log(f"📂 Scanning input directory: {input_dir}")
        pipeline = PipelineOrchestrator(config)
        results = pipeline.run(
            input_dir=input_dir,
            progress_callback=progress_cb,
        )

        if not results:
            add_log("⚠️ No files were processed")
            update_state(
                is_running=False,
                status="completed",
                completed_at=datetime.now().isoformat(),
                summary={"files_total": 0, "files_success": 0},
            )
            return

        # Export
        add_log("📦 Exporting dataset...")
        exporter = DatasetExporter(config)
        records = pipeline.get_output_records()

        export_result = exporter.export(
            records=records,
            output_dir=OUTPUT_DIR,
        )

        summary = pipeline.get_summary()
        exporter.export_log(summary, OUTPUT_DIR)

        add_log(f"✅ Export complete: {export_result['records_count']} records")
        add_log(f"📊 Output: {os.path.basename(export_result['path'] or 'N/A')}")
        add_log(f"💰 Cost: ${summary.get('cost_today_usd', 0):.4f}")

        update_state(
            is_running=False,
            status="completed",
            progress_pct=100,
            completed_at=datetime.now().isoformat(),
            summary=summary,
            export_result=export_result,
        )
        add_log("🎉 Pipeline completed successfully.")

    except Exception as e:
        logger.error("Pipeline thread error: %s", str(e), exc_info=True)
        add_log(f"❌ Error: {str(e)}")
        update_state(
            is_running=False,
            status="error",
            error=str(e),
            completed_at=datetime.now().isoformat(),
        )


# ─── Routes: Pages ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Main page."""
    return render_template("index.html")


# ─── Routes: API ──────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload files for processing."""
    if pipeline_state["is_running"]:
        return jsonify({"error": "Pipeline is already running"}), 409

    files = request.files.getlist("files")
    config_file = request.files.get("config")

    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No files uploaded"}), 400

    # Create session directory
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    session_dir = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    uploaded = []
    for f in files:
        if f.filename and f.filename != "":
            # Secure filename
            safe_name = Path(f.filename).name
            filepath = os.path.join(session_dir, safe_name)
            f.save(filepath)
            uploaded.append(safe_name)

    # Save config if provided
    config_path = None
    if config_file and config_file.filename:
        config_path = os.path.join(session_dir, "config.inp")
        config_file.save(config_path)
    else:
        # Copy default config
        default_config = os.path.join(INPUT_DIR, "config.inp")
        if os.path.isfile(default_config):
            config_path = os.path.join(session_dir, "config.inp")
            shutil.copy2(default_config, config_path)

    logger.info("Upload: %d files to %s", len(uploaded), session_id)

    return jsonify({
        "session_id": session_id,
        "files": uploaded,
        "total": len(uploaded),
        "config": bool(config_path),
    })


@app.route("/api/start", methods=["POST"])
def api_start():
    """Start pipeline processing."""
    if pipeline_state["is_running"]:
        return jsonify({"error": "Pipeline is already running"}), 409

    data = request.get_json() or {}
    session_id = data.get("session_id")

    if session_id:
        input_dir = os.path.join(UPLOAD_DIR, session_id)
        if not os.path.isdir(input_dir):
            return jsonify({"error": f"Session not found: {session_id}"}), 404
    else:
        input_dir = INPUT_DIR

    # Find config
    config_path = None
    for candidate in ["config.inp", "standalize-knowledge.inp", "pipeline.inp"]:
        p = os.path.join(input_dir, candidate)
        if os.path.isfile(p):
            config_path = p
            break

    # Check API key
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        return jsonify({
            "error": "GEMINI_API_KEY not configured. Edit .env file."
        }), 400

    # Start background thread
    thread = threading.Thread(
        target=run_pipeline_thread,
        args=(input_dir, config_path),
        daemon=True,
    )
    thread.start()

    return jsonify({"status": "started", "input_dir": input_dir})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop running pipeline."""
    if not pipeline_state["is_running"]:
        return jsonify({"error": "Pipeline is not running"}), 400

    update_state(status="stopping")
    add_log("⏹ Stop requested...")

    return jsonify({"status": "stopping"})


@app.route("/api/status")
def api_status():
    """Get current pipeline status."""
    with pipeline_lock:
        return jsonify(dict(pipeline_state))


@app.route("/api/files")
def api_files():
    """List output files available for download."""
    files = []

    if os.path.isdir(OUTPUT_DIR):
        for f in sorted(os.listdir(OUTPUT_DIR), reverse=True):
            filepath = os.path.join(OUTPUT_DIR, f)
            if os.path.isfile(filepath):
                stat = os.stat(filepath)
                files.append({
                    "name": f,
                    "size_bytes": stat.st_size,
                    "size_display": _format_size(stat.st_size),
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                })

    return jsonify({"files": files, "total": len(files)})


@app.route("/api/download/<filename>")
def api_download(filename):
    """Download an output file."""
    safe_name = Path(filename).name  # prevent path traversal
    filepath = os.path.join(OUTPUT_DIR, safe_name)

    if not os.path.isfile(filepath):
        return jsonify({"error": "File not found"}), 404

    return send_file(
        filepath,
        as_attachment=True,
        download_name=safe_name,
    )


@app.route("/api/preview/<filename>")
def api_preview(filename):
    """Preview first N records of a dataset file."""
    safe_name = Path(filename).name
    filepath = os.path.join(OUTPUT_DIR, safe_name)

    if not os.path.isfile(filepath):
        return jsonify({"error": "File not found"}), 404

    records = []
    max_records = int(request.args.get("limit", 5))

    try:
        if filepath.endswith(".jsonl") or filepath.endswith(".jsonl.gz"):
            records = DatasetExporter.read_jsonl(filepath)[:max_records]
        elif filepath.endswith(".json"):
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "dataset" in data:
                records = data["dataset"][:max_records]
            elif isinstance(data, list):
                records = data[:max_records]
            else:
                records = [data]
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "filename": safe_name,
        "preview_count": len(records),
        "records": records,
    })


@app.route("/api/usage")
def api_usage():
    """Get token usage report."""
    try:
        config = ConfigParser(
            settings_path=os.path.join(PROJECT_ROOT, "config", "settings.yaml"),
        )
        from src.core.token_manager import TokenManager
        tm = TokenManager(config)
        return jsonify(tm.get_usage_report())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/config", methods=["GET"])
def api_get_config():
    """Get current config."""
    try:
        config = ConfigParser(
            inp_path=os.path.join(INPUT_DIR, "config.inp"),
            settings_path=os.path.join(PROJECT_ROOT, "config", "settings.yaml"),
        )
        return jsonify(config.to_dict())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/config", methods=["POST"])
def api_save_config():
    """Save config to input/config.inp."""
    if pipeline_state["is_running"]:
        return jsonify({"error": "Cannot change config while pipeline is running"}), 409

    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        config_path = os.path.join(INPUT_DIR, "config.inp")
        lines = [
            "# Standalize Knowledge Platform configuration",
            f"# Updated: {datetime.now().isoformat()}",
            "",
        ]

        for section, values in data.items():
            if isinstance(values, dict):
                lines.append(f"[{section}]")
                for key, val in values.items():
                    if isinstance(val, list):
                        val = ", ".join(str(v) for v in val)
                    elif isinstance(val, bool):
                        val = str(val).lower()
                    lines.append(f"{key} = {val}")
                lines.append("")

        with open(config_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return jsonify({"status": "saved", "path": config_path})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/cleanup", methods=["POST"])
def api_cleanup():
    """Clean up upload directories."""
    try:
        count = 0
        if os.path.isdir(UPLOAD_DIR):
            for d in os.listdir(UPLOAD_DIR):
                dpath = os.path.join(UPLOAD_DIR, d)
                if os.path.isdir(dpath):
                    shutil.rmtree(dpath)
                    count += 1
        return jsonify({"status": "cleaned", "removed": count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _format_size(size_bytes: int) -> str:
    """Format bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = os.getenv("WEB_HOST", "0.0.0.0")
    port = int(os.getenv("WEB_PORT", 8266))
    debug = os.getenv("WEB_DEBUG", "false").lower() == "true"

    print()
    print("╔═══════════════════════════════════════════════════════╗")
    print("║      Standalize Knowledge Platform - Web UI          ║")
    print(f"║      🌐 http://0.0.0.0:{port}                         ║")
    print("╚═══════════════════════════════════════════════════════╝")
    print()

    # Check API key
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        print("  ⚠️  WARNING: GEMINI_API_KEY not set!")
        print(f"  Edit: {os.path.join(PROJECT_ROOT, '.env')}")
        print()

    app.run(
        host=host,
        port=port,
        debug=debug,
        threaded=True,
    )
