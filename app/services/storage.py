# app/services/storage.py
import os
import tempfile
import shutil
from pathlib import Path
from uuid import uuid4
from typing import Optional


class LocalStorage:
    """
    Simple local storage backend for saving uploaded files.
    Can be swapped with S3 or other cloud storage in the future.
    """

    def __init__(self, base_path: str = "./uploads", url_prefix: Optional[str] = None):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

        # Optional prefix for building public URLs (e.g., http://localhost:8000/uploads/)
        self.url_prefix = url_prefix.rstrip("/") if url_prefix else None

    def _sanitize_ext(self, ext: str) -> str:
        """Ensure extension is safe and starts with '.'"""
        if not ext.startswith("."):
            ext = "." + ext
        # Allow only alnum extensions up to 5 chars
        ext = "".join(ch for ch in ext if ch.isalnum() or ch == ".")
        return ext[:6] if ext else ".jpg"

    def save_bytes(self, data: bytes, ext: str = ".jpg") -> str:
        """
        Save raw bytes as a file under base_path.
        Returns the absolute file path or URL (if url_prefix is configured).
        """
        ext = self._sanitize_ext(ext)
        fname = f"{uuid4().hex}{ext}"
        final_path = self.base_path / fname

        # Atomic write: write to temp and then move
        try:
            with tempfile.NamedTemporaryFile(delete=False, dir=self.base_path) as tmp:
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp_path = tmp.name
            shutil.move(tmp_path, final_path)
        except Exception as e:
            raise RuntimeError(f"Failed to save file: {e}") from e

        if self.url_prefix:
            return f"{self.url_prefix}/{fname}"
        return str(final_path.resolve())
