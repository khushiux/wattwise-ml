"""Official UCI ElectricityLoadDiagrams20112014 dataset download utilities.

Never substitutes fabricated or synthetic data if the official download fails.
Instead, raises DatasetDownloadError with clear manual download instructions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

logger = logging.getLogger("wattwise.data.download")

DATASET_NAME = "ElectricityLoadDiagrams20112014"
UCI_DATASET_ID = 321
UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014"
OFFICIAL_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
)
DEFAULT_RAW_FILENAME = "LD2011_2014.txt"
DATASET_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
DATASET_CITATION = (
    "Trindade, A. (2015). ElectricityLoadDiagrams20112014 [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C58C86"
)


class DatasetDownloadError(RuntimeError):
    """Raised when automated dataset acquisition or archive verification fails."""


@dataclass(frozen=True)
class DownloadResult:
    """Metadata describing an acquired and verified dataset file."""

    dataset_name: str
    uci_dataset_id: int
    source_url: str
    dataset_page: str
    license: str
    citation: str
    acquired_at_utc: str
    zip_path: str
    extracted_file_path: str
    zip_size_bytes: int
    extracted_size_bytes: int
    sha256_extracted: str
    known_restrictions: str

    def to_dict(self) -> dict[str, str | int]:
        """Return a JSON-serializable dictionary of acquisition metadata."""
        return asdict(self)


def manual_download_instructions(raw_dir: Path) -> str:
    """Return clear instructions for manually acquiring the official UCI dataset."""
    target_file = (raw_dir / DEFAULT_RAW_FILENAME).resolve()
    return (
        f"Manual Download Instructions for {DATASET_NAME} (UCI ID {UCI_DATASET_ID}):\n"
        f"1. Visit the official UCI page: {UCI_DATASET_PAGE}\n"
        f"2. Download the dataset archive from: {OFFICIAL_ZIP_URL}\n"
        f"3. Extract '{DEFAULT_RAW_FILENAME}' into: {raw_dir.resolve()}\n"
        f"4. Verify the file exists at: {target_file}\n"
        f"License: {DATASET_LICENSE}\n"
        f"Citation: {DATASET_CITATION}"
    )


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_member(archive: zipfile.ZipFile, member_name: str, dest_dir: Path) -> Path:
    """Extract a single archive member safely, preventing zip-slip path traversal."""
    resolved_dest = dest_dir.resolve()
    target_name = Path(member_name).name
    if not target_name:
        raise DatasetDownloadError(f"Invalid archive member name: {member_name!r}")
    target_path = (resolved_dest / target_name).resolve()
    if resolved_dest not in target_path.parents:
        raise DatasetDownloadError(f"Unsafe archive path detected: {member_name!r}")

    with archive.open(member_name, "r") as src, target_path.open("wb") as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
    return target_path


def download_uci_dataset(
    raw_dir: Path,
    force: bool = False,
    timeout: int = 120,
    zip_url: str = OFFICIAL_ZIP_URL,
) -> DownloadResult:
    """Download, verify, and extract the official UCI ElectricityLoadDiagrams20112014 dataset.

    Parameters
    ----------
    raw_dir:
        Destination directory for raw archive and extracted ``LD2011_2014.txt``.
    force:
        If True, re-download even when ``LD2011_2014.txt`` already exists.
    timeout:
        HTTP request timeout in seconds.
    zip_url:
        Official download URL (parameterized for testing).
    """
    raw_dir = raw_dir.resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "electricityloaddiagrams20112014.zip"
    extracted_path = raw_dir / DEFAULT_RAW_FILENAME
    manifest_path = raw_dir / "dataset_manifest.json"

    if extracted_path.exists() and not force:
        logger.info("Found existing raw dataset at %s; skipping download.", extracted_path)
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            return DownloadResult(**data)
        result = DownloadResult(
            dataset_name=DATASET_NAME,
            uci_dataset_id=UCI_DATASET_ID,
            source_url=zip_url,
            dataset_page=UCI_DATASET_PAGE,
            license=DATASET_LICENSE,
            citation=DATASET_CITATION,
            acquired_at_utc=datetime.now(timezone.utc).isoformat(),
            zip_path=str(zip_path) if zip_path.exists() else "",
            extracted_file_path=str(extracted_path),
            zip_size_bytes=zip_path.stat().st_size if zip_path.exists() else 0,
            extracted_size_bytes=extracted_path.stat().st_size,
            sha256_extracted=compute_sha256(extracted_path),
            known_restrictions=(
                "CC BY 4.0 attribution required. Historical research benchmark; "
                "not validated for live grid operations or fault/theft detection."
            ),
        )
        manifest_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return result

    logger.info("Downloading %s from %s ...", DATASET_NAME, zip_url)
    temp_zip_path = raw_dir / "electricityloaddiagrams20112014.zip.part"
    try:
        with requests.get(zip_url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            next_log_mb = 25
            with temp_zip_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    downloaded_mb = downloaded / (1024 * 1024)
                    if downloaded_mb >= next_log_mb:
                        if total_bytes > 0:
                            pct = 100.0 * downloaded / total_bytes
                            logger.info("Downloaded %.1f MB (%.1f%%)", downloaded_mb, pct)
                        else:
                            logger.info("Downloaded %.1f MB", downloaded_mb)
                        next_log_mb += 25
        temp_zip_path.replace(zip_path)
    except requests.RequestException as exc:
        if temp_zip_path.exists():
            temp_zip_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Automated download failed: {exc}\n\n{manual_download_instructions(raw_dir)}"
        ) from exc

    logger.info("Verifying and extracting zip archive %s ...", zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise DatasetDownloadError(f"Corrupted file inside archive: {bad_member}")

            members = [m for m in archive.namelist() if not m.endswith("/")]
            txt_members = [m for m in members if Path(m).name == DEFAULT_RAW_FILENAME]
            if not txt_members:
                # Fallback: check for any .txt file inside archive
                txt_members = [m for m in members if m.lower().endswith(".txt")]
            if not txt_members:
                raise DatasetDownloadError(
                    f"Expected '{DEFAULT_RAW_FILENAME}' inside archive, found: {members}"
                )

            extracted_path = _safe_extract_member(archive, txt_members[0], raw_dir)
    except zipfile.BadZipFile as exc:
        raise DatasetDownloadError(
            f"Downloaded file is not a valid zip archive: {exc}\n\n"
            f"{manual_download_instructions(raw_dir)}"
        ) from exc

    result = DownloadResult(
        dataset_name=DATASET_NAME,
        uci_dataset_id=UCI_DATASET_ID,
        source_url=zip_url,
        dataset_page=UCI_DATASET_PAGE,
        license=DATASET_LICENSE,
        citation=DATASET_CITATION,
        acquired_at_utc=datetime.now(timezone.utc).isoformat(),
        zip_path=str(zip_path),
        extracted_file_path=str(extracted_path),
        zip_size_bytes=zip_path.stat().st_size,
        extracted_size_bytes=extracted_path.stat().st_size,
        sha256_extracted=compute_sha256(extracted_path),
        known_restrictions=(
            "CC BY 4.0 attribution required. Historical research benchmark; "
            "not validated for live grid operations or fault/theft detection."
        ),
    )
    manifest_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    logger.info(
        "Dataset ready at %s (%.2f MB, SHA-256: %s...)",
        extracted_path,
        result.extracted_size_bytes / (1024 * 1024),
        result.sha256_extracted[:12],
    )
    return result
