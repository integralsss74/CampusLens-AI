"""Environment check and PDF download helper for CampusLens AI."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_PDF_PATH, DOCUMENT_SOURCE_URL, DOCUMENTS_DIR
from src.llm import OllamaClient


def download_pdf(url: str = DOCUMENT_SOURCE_URL, dest: Path = DEFAULT_PDF_PATH) -> Path:
    """Download the official AICTE Model Curriculum PDF if not already present."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[OK] PDF already exists: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"[INFO] Downloading official AICTE PDF from:\n  {url}")
    headers = {"User-Agent": "CampusLens-AI/1.0 (Academic Internship Assignment)"}
    resp = requests.get(url, headers=headers, timeout=60, stream=True)
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"[OK] Saved PDF to {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def main() -> None:
    print("=== CampusLens AI Setup Check ===")
    print(f"Python version : {sys.version.split()[0]}")
    print(f"Git available  : {shutil.which('git') is not None}")
    print(f"Ollama in PATH : {shutil.which('ollama') is not None}")

    status = OllamaClient().check_status()
    print(f"Ollama server  : {'Running' if status.server_running else 'Not running'}")
    print(f"Target model   : {status.selected_model} ({'Available' if status.model_available else 'Not pulled'})")

    try:
        download_pdf()
    except Exception as exc:
        print(f"[WARN] Could not download PDF automatically: {exc}")
        print(f"       Download manually from: {DOCUMENT_SOURCE_URL}")
        print(f"       And save it to: {DEFAULT_PDF_PATH}")


if __name__ == "__main__":
    main()
