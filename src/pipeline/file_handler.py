"""
═══════════════════════════════════════════
  Standalize Knowledge Platform - File Handler
  Read various file formats, scan directories
═══════════════════════════════════════════
"""

import csv
import io
import logging
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("openclaw.filehandler")


class FileInfo:
    """
    Metadata about a single input file.
    """

    def __init__(
        self,
        path: str,
        filename: str,
        extension: str,
        size_bytes: int,
        is_image: bool = False,
        is_pdf: bool = False,
    ):
        self.path = path
        self.filename = filename
        self.extension = extension.lower().strip(".")
        self.size_bytes = size_bytes
        self.size_mb = size_bytes / (1024 * 1024)
        self.is_image = is_image
        self.is_pdf = is_pdf

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "filename": self.filename,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_mb, 2),
            "is_image": self.is_image,
            "is_pdf": self.is_pdf,
        }

    def __repr__(self) -> str:
        return f"<FileInfo '{self.filename}' ext=.{self.extension} size={self.size_mb:.1f}MB>"


class FileHandler:
    """
    Handles file scanning, reading, and content extraction.

    Supported formats:
      📄 Text:  .txt, .csv, .rtf
      📑 Docs:  .docx, .doc (via python-docx / libreoffice)
      📊 Excel: .xlsx (via openpyxl)
      📎 PDF:   .pdf (via PyPDF2, image pages → OCR)
      🖼️ Image: .png, .jpg, .jpeg, .webp, .bmp, .tiff
    """

    IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"}
    TEXT_EXTENSIONS = {"txt", "csv", "rtf", "md", "log"}
    DOC_EXTENSIONS = {"docx", "doc", "odt"}
    EXCEL_EXTENSIONS = {"xlsx", "xls"}
    PDF_EXTENSIONS = {"pdf"}

    def __init__(self, config: "ConfigParser"):
        self.config = config
        self.accepted_types = set(config.get_file_types())
        self.max_file_size_mb = float(config.get("input.max_file_size_mb", 50))
        self.max_file_size_bytes = int(self.max_file_size_mb * 1024 * 1024)
        self.skip_empty = bool(config.get("input.skip_empty_files", True))
        self.recursive = bool(config.get("input.recursive_scan", False))

        logger.info(
            "FileHandler: accepted=%s, max_size=%dMB, recursive=%s",
            self.accepted_types, self.max_file_size_mb, self.recursive,
        )

    # ─── Directory Scanning ──────────────────────────────────────────────

    def scan_directory(self, directory: str) -> List[FileInfo]:
        """
        Scan a directory for valid input files.

        Args:
            directory: Path to scan

        Returns:
            List of FileInfo objects for valid files
        """
        if not os.path.isdir(directory):
            logger.error("Directory not found: %s", directory)
            return []

        files = []
        skipped = {"type": 0, "size": 0, "empty": 0, "error": 0}

        if self.recursive:
            walker = os.walk(directory)
        else:
            # Only top level
            walker = [(directory, [], os.listdir(directory))]

        for root, dirs, filenames in walker:
            # Skip hidden directories and output/config dirs
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".") and d not in ("output", "logs", "data", "__pycache__")
            ]

            for fname in sorted(filenames):
                # Skip hidden files, config files
                if fname.startswith(".") or fname.endswith(".inp"):
                    continue

                filepath = os.path.join(root, fname)
                ext = Path(fname).suffix.lower().strip(".")

                # Check extension
                if ext not in self.accepted_types:
                    skipped["type"] += 1
                    logger.debug("Skipping (type): %s", fname)
                    continue

                # Check file exists and size
                try:
                    stat = os.stat(filepath)
                except OSError:
                    skipped["error"] += 1
                    continue

                if stat.st_size == 0 and self.skip_empty:
                    skipped["empty"] += 1
                    logger.debug("Skipping (empty): %s", fname)
                    continue

                if stat.st_size > self.max_file_size_bytes:
                    skipped["size"] += 1
                    logger.warning(
                        "Skipping (too large): %s (%.1fMB > %.1fMB)",
                        fname, stat.st_size / 1024 / 1024, self.max_file_size_mb,
                    )
                    continue

                # Create FileInfo
                file_info = FileInfo(
                    path=filepath,
                    filename=fname,
                    extension=ext,
                    size_bytes=stat.st_size,
                    is_image=ext in self.IMAGE_EXTENSIONS,
                    is_pdf=ext in self.PDF_EXTENSIONS,
                )
                files.append(file_info)

        logger.info(
            "Scan complete: %d valid files found in '%s' "
            "(skipped: %d type, %d size, %d empty, %d error)",
            len(files), directory,
            skipped["type"], skipped["size"], skipped["empty"], skipped["error"],
        )

        return files

    # ─── File Reading ────────────────────────────────────────────────────

    def read_file(self, file_info: FileInfo) -> Dict[str, Any]:
        """
        Read file content based on its type.

        Returns:
            Dict with keys:
              - text: extracted text (str, may be empty for images)
              - image_data: raw bytes if image (bytes or None)
              - image_mime: MIME type if image (str or None)
              - pdf_images: list of (bytes, mime) if scanned PDF
              - pages: number of pages (for PDF)
              - success: bool
              - error: str or None
        """
        ext = file_info.extension

        try:
            if ext in self.TEXT_EXTENSIONS:
                return self._read_text(file_info)
            elif ext in self.DOC_EXTENSIONS:
                return self._read_docx(file_info)
            elif ext in self.EXCEL_EXTENSIONS:
                return self._read_xlsx(file_info)
            elif ext in self.PDF_EXTENSIONS:
                return self._read_pdf(file_info)
            elif ext in self.IMAGE_EXTENSIONS:
                return self._read_image(file_info)
            else:
                return {
                    "text": "",
                    "image_data": None,
                    "image_mime": None,
                    "pdf_images": None,
                    "pages": 0,
                    "success": False,
                    "error": f"Unsupported extension: .{ext}",
                }
        except Exception as e:
            logger.error("Failed to read %s: %s", file_info.filename, str(e))
            return {
                "text": "",
                "image_data": None,
                "image_mime": None,
                "pdf_images": None,
                "pages": 0,
                "success": False,
                "error": str(e),
            }

    # ─── Text Files ──────────────────────────────────────────────────────

    def _read_text(self, file_info: FileInfo) -> Dict[str, Any]:
        """Read plain text files (.txt, .md, .csv, etc.)."""
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "ascii"]
        text = None

        for enc in encodings:
            try:
                with open(file_info.path, "r", encoding=enc) as f:
                    text = f.read()
                break
            except (UnicodeDecodeError, UnicodeError):
                continue

        if text is None:
            # Last resort: read as binary
            try:
                with open(file_info.path, "rb") as f:
                    raw = f.read()
                text = raw.decode("utf-8", errors="replace")
            except Exception as e:
                return self._error_result(f"Cannot decode file: {e}")

        # Special handling for CSV
        if file_info.extension == "csv":
            text = self._csv_to_text(text)

        logger.debug("Read text: %s (%d chars)", file_info.filename, len(text))
        return self._text_result(text)

    def _csv_to_text(self, raw_text: str) -> str:
        """Convert CSV content to readable text."""
        try:
            reader = csv.reader(io.StringIO(raw_text))
            rows = list(reader)
            if not rows:
                return raw_text

            # Convert to markdown table
            lines = []
            header = rows[0]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join(["---"] * len(header)) + " |")

            for row in rows[1:]:
                # Pad row if needed
                while len(row) < len(header):
                    row.append("")
                lines.append("| " + " | ".join(row[:len(header)]) + " |")

            return "\n".join(lines)
        except Exception:
            return raw_text

    # ─── DOCX Files ──────────────────────────────────────────────────────

    def _read_docx(self, file_info: FileInfo) -> Dict[str, Any]:
        """Read .docx files using python-docx."""
        try:
            from docx import Document
        except ImportError:
            logger.error("python-docx not installed. Cannot read .docx files.")
            return self._error_result("python-docx not installed")

        ext = file_info.extension

        # .doc files need libreoffice conversion
        if ext == "doc":
            return self._read_doc_legacy(file_info)

        try:
            doc = Document(file_info.path)
            paragraphs = []

            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    # Preserve heading styles
                    if para.style and para.style.name.startswith("Heading"):
                        level = para.style.name.replace("Heading ", "").strip()
                        try:
                            level_num = int(level)
                            prefix = "#" * level_num + " "
                        except ValueError:
                            prefix = "## "
                        paragraphs.append(prefix + text)
                    else:
                        paragraphs.append(text)

            # Also extract tables
            for table in doc.tables:
                table_text = self._extract_docx_table(table)
                if table_text:
                    paragraphs.append(table_text)

            full_text = "\n\n".join(paragraphs)
            logger.debug(
                "Read DOCX: %s (%d paragraphs, %d chars)",
                file_info.filename, len(paragraphs), len(full_text),
            )
            return self._text_result(full_text)

        except Exception as e:
            logger.error("DOCX read error: %s", str(e))
            return self._error_result(f"DOCX read error: {e}")

    def _extract_docx_table(self, table) -> str:
        """Convert a docx table to markdown format."""
        try:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(cells)

            if not rows:
                return ""

            lines = []
            lines.append("| " + " | ".join(rows[0]) + " |")
            lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
            for row in rows[1:]:
                while len(row) < len(rows[0]):
                    row.append("")
                lines.append("| " + " | ".join(row[:len(rows[0])]) + " |")

            return "\n".join(lines)
        except Exception:
            return ""

    def _read_doc_legacy(self, file_info: FileInfo) -> Dict[str, Any]:
        """Read .doc files using libreoffice conversion."""
        import subprocess
        import tempfile

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                cmd = [
                    "libreoffice", "--headless", "--convert-to", "txt:Text",
                    "--outdir", tmpdir, file_info.path,
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=60,
                )

                if result.returncode != 0:
                    return self._error_result(
                        f"LibreOffice conversion failed: {result.stderr[:200]}"
                    )

                # Find converted file
                txt_files = list(Path(tmpdir).glob("*.txt"))
                if not txt_files:
                    return self._error_result("No output from LibreOffice conversion")

                with open(txt_files[0], "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()

                return self._text_result(text)

        except subprocess.TimeoutExpired:
            return self._error_result("LibreOffice conversion timed out")
        except FileNotFoundError:
            return self._error_result("LibreOffice not installed")
        except Exception as e:
            return self._error_result(f"Doc conversion error: {e}")

    # ─── Excel Files ─────────────────────────────────────────────────────

    def _read_xlsx(self, file_info: FileInfo) -> Dict[str, Any]:
        """Read .xlsx files using openpyxl."""
        try:
            from openpyxl import load_workbook
        except ImportError:
            return self._error_result("openpyxl not installed")

        try:
            wb = load_workbook(file_info.path, read_only=True, data_only=True)
            all_text = []

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                all_text.append(f"## Sheet: {sheet_name}\n")

                rows = list(ws.iter_rows(values_only=True))
                if not rows:
                    continue

                # Convert to markdown table
                header = [str(c) if c is not None else "" for c in rows[0]]
                all_text.append("| " + " | ".join(header) + " |")
                all_text.append("| " + " | ".join(["---"] * len(header)) + " |")

                for row in rows[1:]:
                    cells = [str(c) if c is not None else "" for c in row]
                    while len(cells) < len(header):
                        cells.append("")
                    all_text.append("| " + " | ".join(cells[:len(header)]) + " |")

                all_text.append("")  # blank line between sheets

            wb.close()

            full_text = "\n".join(all_text)
            logger.debug(
                "Read XLSX: %s (%d sheets, %d chars)",
                file_info.filename, len(wb.sheetnames), len(full_text),
            )
            return self._text_result(full_text)

        except Exception as e:
            return self._error_result(f"XLSX read error: {e}")

    # ─── PDF Files ───────────────────────────────────────────────────────

    def _read_pdf(self, file_info: FileInfo) -> Dict[str, Any]:
        """
        Read PDF files.
        Tries text extraction first.
        Falls back to page-by-page image OCR if no text found.
        """
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            return self._error_result("PyPDF2 not installed")

        try:
            reader = PdfReader(file_info.path)
            num_pages = len(reader.pages)
            all_text = []
            has_text = False

            for i, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        has_text = True
                        all_text.append(page_text)
                except Exception as e:
                    logger.debug("PDF page %d extraction error: %s", i + 1, e)
                    all_text.append("")

            full_text = "\n\n".join(all_text).strip()

            # If text was extracted successfully
            if has_text and len(full_text) > 50:
                logger.debug(
                    "Read PDF (text): %s (%d pages, %d chars)",
                    file_info.filename, num_pages, len(full_text),
                )
                return {
                    "text": full_text,
                    "image_data": None,
                    "image_mime": None,
                    "pdf_images": None,
                    "pages": num_pages,
                    "success": True,
                    "error": None,
                }

            # PDF is likely scanned → need OCR
            logger.info(
                "PDF has no extractable text, will need OCR: %s (%d pages)",
                file_info.filename, num_pages,
            )

            pdf_images = self._pdf_to_images(file_info.path, num_pages)

            return {
                "text": "",
                "image_data": None,
                "image_mime": None,
                "pdf_images": pdf_images,
                "pages": num_pages,
                "success": True,
                "error": None,
            }

        except Exception as e:
            return self._error_result(f"PDF read error: {e}")

    def _pdf_to_images(
        self, pdf_path: str, num_pages: int
    ) -> List[Tuple[bytes, str]]:
        """
        Convert PDF pages to images using poppler (pdftoppm).
        Returns list of (image_bytes, mime_type).
        """
        import subprocess
        import tempfile

        images = []

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Use pdftoppm (from poppler-utils)
                cmd = [
                    "pdftoppm",
                    "-png",
                    "-r", "200",  # 200 DPI
                    pdf_path,
                    os.path.join(tmpdir, "page"),
                ]
                result = subprocess.run(
                    cmd, capture_output=True, timeout=120,
                )

                if result.returncode != 0:
                    logger.error(
                        "pdftoppm failed: %s",
                        result.stderr.decode()[:200],
                    )
                    return images

                # Read generated images
                png_files = sorted(Path(tmpdir).glob("page-*.png"))
                for png_file in png_files:
                    with open(png_file, "rb") as f:
                        img_bytes = f.read()
                    images.append((img_bytes, "image/png"))

                logger.debug(
                    "PDF→Images: %d pages converted", len(images),
                )

        except subprocess.TimeoutExpired:
            logger.error("PDF to image conversion timed out")
        except FileNotFoundError:
            logger.error(
                "pdftoppm not found. Install: apt-get install poppler-utils"
            )
        except Exception as e:
            logger.error("PDF to image error: %s", str(e))

        return images

    # ─── Image Files ─────────────────────────────────────────────────────

    def _read_image(self, file_info: FileInfo) -> Dict[str, Any]:
        """Read image files for OCR processing."""
        mime_map = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "webp": "image/webp",
            "bmp": "image/bmp",
            "tiff": "image/tiff",
            "tif": "image/tiff",
            "gif": "image/gif",
        }

        mime_type = mime_map.get(
            file_info.extension, "image/png"
        )

        try:
            with open(file_info.path, "rb") as f:
                image_data = f.read()

            logger.debug(
                "Read image: %s (%s, %d bytes)",
                file_info.filename, mime_type, len(image_data),
            )

            return {
                "text": "",
                "image_data": image_data,
                "image_mime": mime_type,
                "pdf_images": None,
                "pages": 1,
                "success": True,
                "error": None,
            }

        except Exception as e:
            return self._error_result(f"Image read error: {e}")

    # ─── Result Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _text_result(text: str) -> Dict[str, Any]:
        return {
            "text": text,
            "image_data": None,
            "image_mime": None,
            "pdf_images": None,
            "pages": 1,
            "success": bool(text and text.strip()),
            "error": None if text and text.strip() else "No text extracted",
        }

    @staticmethod
    def _error_result(error: str) -> Dict[str, Any]:
        return {
            "text": "",
            "image_data": None,
            "image_mime": None,
            "pdf_images": None,
            "pages": 0,
            "success": False,
            "error": error,
        }
