from __future__ import annotations

import html
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, unquote
from urllib.request import Request, urlopen

import config

try:
    import pandas as pd
except ImportError:  # pragma: no cover - handled at runtime for clearer CLI output.
    pd = None


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


OFFICIAL_PAGE_URL = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
OFFICIAL_SHAREPOINT_FALLBACK = (
    "https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/"
    "EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag"
)
TIMEOUT_SECONDS = 30
USER_AGENT = "LXE-IDS data downloader (academic research)"


@dataclass
class DatasetTarget:
    name: str
    path: Path
    expected_rows: int


@dataclass
class ValidationResult:
    name: str
    path: Path
    status: str
    readable: bool
    rows: Optional[int]
    has_label: bool
    has_attack_cat: bool
    row_count_ok: bool
    message: str


TARGETS = [
    DatasetTarget("training", config.TRAIN_CSV, 175_341),
    DatasetTarget("testing", config.TEST_CSV, 82_332),
]


class DownloadError(RuntimeError):
    pass


def make_request(url: str) -> Request:
    return Request(url, headers={"User-Agent": USER_AGENT})


def read_url_text(url: str, max_bytes: int = 2_000_000) -> tuple[str, str]:
    try:
        with urlopen(make_request(url), timeout=TIMEOUT_SECONDS) as response:
            final_url = response.geturl()
            raw = response.read(max_bytes)
    except HTTPError as exc:
        raise DownloadError(f"HTTP {exc.code} while opening {url}") from None
    except URLError as exc:
        raise DownloadError(f"Network error while opening {url}: {exc.reason}") from None
    except TimeoutError:
        raise DownloadError(f"Timeout while opening {url}") from None
    except OSError as exc:
        raise DownloadError(f"OS error while opening {url}: {exc}") from None

    text = raw.decode("utf-8", errors="replace")
    return text, final_url


def extract_links(page_html: str) -> list[str]:
    links = re.findall(r'href=["\']([^"\']+)["\']', page_html, flags=re.IGNORECASE)
    return [html.unescape(link) for link in links]


def find_official_links() -> tuple[dict[str, str], Optional[str]]:
    page_html, _ = read_url_text(OFFICIAL_PAGE_URL)
    links = extract_links(page_html)

    csv_links: dict[str, str] = {}
    for target in TARGETS:
        for link in links:
            absolute_link = urljoin(OFFICIAL_PAGE_URL, link)
            if target.path.name in unquote(absolute_link):
                csv_links[target.path.name] = absolute_link
                break

    sharepoint_link = None
    for link in links:
        absolute_link = urljoin(OFFICIAL_PAGE_URL, link)
        if "unsw-my.sharepoint.com" in absolute_link:
            sharepoint_link = absolute_link
            break

    return csv_links, sharepoint_link or OFFICIAL_SHAREPOINT_FALLBACK


def inspect_sharepoint_link(sharepoint_url: str) -> None:
    page_text, final_url = read_url_text(sharepoint_url, max_bytes=128_000)
    if "login.microsoftonline.com" in final_url or "Sign in to your account" in page_text:
        raise DownloadError(
            "The official SharePoint folder redirects to Microsoft sign-in, "
            "so direct scripted download is not available in this environment."
        )

    raise DownloadError(
        "The official page did not expose direct CSV file links. "
        "The SharePoint folder may require browser interaction."
    )


def download_file(url: str, destination: Path) -> None:
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(make_request(url), timeout=TIMEOUT_SECONDS) as response:
            final_url = response.geturl()
            if "login.microsoftonline.com" in final_url:
                raise DownloadError("Download URL redirects to Microsoft sign-in.")
            with tmp_path.open("wb") as output:
                shutil.copyfileobj(response, output)
    except DownloadError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    except HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise DownloadError(f"HTTP {exc.code} while downloading {url}") from None
    except URLError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise DownloadError(f"Network error while downloading {url}: {exc.reason}") from None
    except TimeoutError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise DownloadError(f"Timeout while downloading {url}") from None
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise DownloadError(f"OS error while downloading {url}: {exc}") from None

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise DownloadError(f"Downloaded file is empty: {destination.name}")

    tmp_path.replace(destination)


def print_manual_download_instructions(reason: str) -> None:
    print("\nAutomatic download failed.")
    print(f"Reason: {reason}")
    print(f"Official page: {OFFICIAL_PAGE_URL}")
    print("Please manually download these official files:")
    for target in TARGETS:
        print(f"- {target.path.name}")
    print(f"Place them in: {config.RAW_DATA_DIR}")
    print("Do not use Kaggle or modified third-party copies unless explicitly requested.")


def validate_file(target: DatasetTarget) -> ValidationResult:
    path = target.path
    if not path.exists():
        return ValidationResult(
            name=target.name,
            path=path,
            status="missing",
            readable=False,
            rows=None,
            has_label=False,
            has_attack_cat=False,
            row_count_ok=False,
            message="file is missing",
        )

    if path.stat().st_size == 0:
        return ValidationResult(
            name=target.name,
            path=path,
            status="invalid",
            readable=False,
            rows=None,
            has_label=False,
            has_attack_cat=False,
            row_count_ok=False,
            message="file exists but is empty",
        )

    if pd is None:
        return ValidationResult(
            name=target.name,
            path=path,
            status="invalid",
            readable=False,
            rows=None,
            has_label=False,
            has_attack_cat=False,
            row_count_ok=False,
            message="pandas is not installed, so CSV readability cannot be checked",
        )

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return ValidationResult(
            name=target.name,
            path=path,
            status="invalid",
            readable=False,
            rows=None,
            has_label=False,
            has_attack_cat=False,
            row_count_ok=False,
            message=f"pandas could not read CSV: {type(exc).__name__}: {exc}",
        )

    rows = int(len(df))
    has_label = config.LABEL_COL in df.columns
    has_attack_cat = config.ATTACK_CAT_COL in df.columns
    row_count_ok = rows == target.expected_rows
    status = "exists" if has_label and has_attack_cat else "invalid"

    messages = []
    if not has_label:
        messages.append(f"missing column: {config.LABEL_COL}")
    if not has_attack_cat:
        messages.append(f"missing column: {config.ATTACK_CAT_COL}")
    if not row_count_ok:
        messages.append(f"expected {target.expected_rows} rows, found {rows}")

    return ValidationResult(
        name=target.name,
        path=path,
        status=status,
        readable=True,
        rows=rows,
        has_label=has_label,
        has_attack_cat=has_attack_cat,
        row_count_ok=row_count_ok,
        message="ok" if not messages else "; ".join(messages),
    )


def attempt_official_download(missing_targets: list[DatasetTarget]) -> Optional[str]:
    if not missing_targets:
        return None

    try:
        csv_links, sharepoint_link = find_official_links()
        missing_links = [
            target for target in missing_targets if target.path.name not in csv_links
        ]

        if missing_links:
            inspect_sharepoint_link(sharepoint_link or OFFICIAL_SHAREPOINT_FALLBACK)

        for target in missing_targets:
            url = csv_links.get(target.path.name)
            if not url:
                raise DownloadError(f"No direct official CSV link found for {target.path.name}.")
            print(f"Downloading {target.path.name} from official UNSW link...")
            download_file(url, target.path)
            print(f"Downloaded: {target.path}")
    except DownloadError as exc:
        return str(exc)

    return None


def print_validation_details(results: list[ValidationResult]) -> None:
    print("\nValidation details:")
    for result in results:
        print(f"- {result.name} file: {result.path}")
        print(f"  status: {result.status}")
        print(f"  readable: {'yes' if result.readable else 'no'}")
        print(f"  rows: {result.rows if result.rows is not None else 'not available'}")
        print(f"  label column: {'yes' if result.has_label else 'no'}")
        print(f"  attack_cat column: {'yes' if result.has_attack_cat else 'no'}")
        if result.readable and not result.row_count_ok:
            print(f"  WARNING: {result.message}")
        elif result.message != "ok":
            print(f"  message: {result.message}")


def print_summary(results: list[ValidationResult]) -> None:
    readable = all(result.readable for result in results)
    if all(result.row_count_ok for result in results):
        row_count_status = "pass"
    elif any(result.readable for result in results):
        row_count_status = "warning"
    else:
        row_count_status = "failed"

    by_name = {result.name: result for result in results}

    print("\n=== Data Download Summary ===")
    print(f"training file: {by_name['training'].status}")
    print(f"testing file: {by_name['testing'].status}")
    print(f"readable: {'yes' if readable else 'no'}")
    print(f"row count check: {row_count_status}")
    print("next step: run python src/eda.py --dataset aux")
    print("=============================")


# =============================================================================
# Edge-IIoTset file discovery and loading
# =============================================================================

EDGE_IEEE_DATAPORT_URL = "https://ieee-dataport.org/documents/edge-iiotset"
EDGE_KAGGLE_URL = (
    "https://www.kaggle.com/datasets/mohamedamineferrag/"
    "edgeiiotset-cyber-security-dataset-of-iot-iiot"
)
TABULAR_EXTENSIONS = {".csv"}
NON_TABULAR_EXTENSIONS = {".pcap", ".pcapng", ".cap"}


def has_kaggle_token() -> bool:
    """Check if a Kaggle API token is available (without making network calls).

    Checks for:
    1. KAGGLE_USERNAME and KAGGLE_KEY environment variables
    2. ~/.kaggle/kaggle.json file existence
    """
    import os

    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists() and kaggle_json.stat().st_size > 0:
        return True

    return False


def print_edge_download_instructions() -> None:
    """Print manual download instructions for Edge-IIoTset.

    If a Kaggle API token is detected, mentions the kaggle CLI option.
    """
    token_available = has_kaggle_token()

    print(
        "\n"
        "=" * 70 + "\n"
        "Edge-IIoTset data not found in data/raw/edge/.\n"
        "\n"
        "Official source (citation):\n"
        f"  {EDGE_IEEE_DATAPORT_URL}\n"
        "\n"
        "Kaggle mirror (optional, requires API token):\n"
        f"  {EDGE_KAGGLE_URL}\n"
    )
    if token_available:
        print(
            "  Kaggle API token detected. You may download via:\n"
            "    kaggle datasets download -d mohamedamineferrag/"
            "edgeiiotset-cyber-security-dataset-of-iot-iiot -p data/raw/edge/ --unzip\n"
        )
    else:
        print(
            "  (No Kaggle API token detected. Set KAGGLE_USERNAME/KAGGLE_KEY\n"
            "   or place kaggle.json in ~/.kaggle/ to enable CLI download.)\n"
        )
    print(
        "Target directory:\n"
        "  data/raw/edge/\n"
        "\n"
        "Please download the CSV / ML-ready tabular files and place them in\n"
        "data/raw/edge/.\n"
        "\n"
        "NOTE: PCAP files are NOT supported by this pipeline. Only pre-extracted\n"
        "tabular CSV files can be processed.\n"
        "=" * 70 + "\n"
    )


def discover_edge_files() -> list[dict]:
    """Scan data/raw/edge/ for existing files and return metadata.

    Returns
    -------
    list[dict]
        List of dicts with keys: path, size, sha256, extension.

    Raises
    ------
    FileNotFoundError
        If data/raw/edge/ does not exist or is empty.
    ValueError
        If only PCAP/non-tabular files are found.
    """
    from data_utils import compute_file_sha256, compute_file_size

    edge_dir = config.EDGE_RAW_DIR
    if not edge_dir.exists():
        edge_dir.mkdir(parents=True, exist_ok=True)

    # Scan all files recursively to discover Edge-IIoTset data.
    all_items = [f for f in edge_dir.rglob("*") if f.is_file()]
    all_extensions = {f.suffix.lower() for f in all_items}
    if all_extensions and all_extensions.issubset(NON_TABULAR_EXTENSIONS):
        raise ValueError(
            f"Only PCAP/network capture files found in {edge_dir}. "
            f"This pipeline requires pre-extracted tabular CSV files. "
            f"Please obtain the ML-ready CSV version of Edge-IIoTset."
        )

    if not all_items:
        print_edge_download_instructions()
        raise FileNotFoundError(
            f"No files found in {edge_dir}. "
            f"Please download Edge-IIoTset CSV files to {edge_dir}."
        )

    all_files = all_items

    file_metadata = []
    for f in all_files:
        file_metadata.append({
            "path": str(f),
            "size": compute_file_size(f),
            "sha256": compute_file_sha256(f),
            "extension": f.suffix.lower(),
        })

    return file_metadata


def select_preferred_edge_csv(valid_paths: list[str]) -> list[str]:
    """Select the preferred Edge-IIoTset dataset CSV from valid paths.

    Prefers ML-EdgeIIoT-dataset.csv; falls back to DNN-EdgeIIoT-dataset.csv;
    falls back to any CSV matching '*edgeiiot*.csv'; falls back to
    all valid paths if no dataset pattern is matched.

    This prevents per-attack and per-sensor CSVs from being treated as the
    primary dataset when a merged dataset CSV is available.
    """
    if not valid_paths:
        return valid_paths

    # Prefer named dataset CSVs
    dataset_csv = [p for p in valid_paths
                   if "edgeiiot" in Path(p).name.lower()]
    if dataset_csv:
        ml = [p for p in dataset_csv
              if Path(p).name.lower().startswith("ml-")]
        return ml if ml else dataset_csv

    # Fallback: return all valid paths unchanged
    return valid_paths


def validate_edge_files(file_metadata: list[dict]) -> list[str]:
    """Validate candidate files and return paths of readable CSV files."""
    valid_paths = []
    for meta in file_metadata:
        ext = meta["extension"]
        if ext not in TABULAR_EXTENSIONS:
            continue
        path = meta["path"]
        try:
            pd.read_csv(path, nrows=5, low_memory=False)
            valid_paths.append(path)
        except Exception:
            continue
    return valid_paths


def select_and_load_edge_csv(
    valid_paths: list[str],
) -> tuple["pd.DataFrame", list[dict]]:
    """Select and load Edge-IIoTset CSV file(s) with column normalization.

    Each CSV is loaded and its columns are normalized via
    ``normalize_all_columns()`` before compatibility checking and
    concatenation. Schema compatibility is determined by the collision-resolved
    final column names (from ``normalize_all_columns``), not simple per-column
    normalization. Column order must also match.

    Parameters
    ----------
    valid_paths : list[str]
        Paths of validated CSV files from validate_edge_files().

    Returns
    -------
    tuple[pd.DataFrame, list[dict]]
        - Loaded DataFrame with normalized column names
        - List of raw file metadata dicts (path, size, sha256)

    Raises
    ------
    ValueError
        If no CSV contains a recognized label column, or if multiple CSVs
        have incompatible schemas (different resolved column lists or order).
    """
    from data_utils import (
        compute_file_sha256,
        compute_file_size,
        normalize_all_columns,
        normalize_column_name,
    )

    if not valid_paths:
        raise ValueError(
            "No valid CSV files found in data/raw/edge/. "
            "Please ensure at least one readable CSV file is present."
        )

    # Phase 1: For each CSV, load header, run full normalize_all_columns(),
    # and detect label/attack_type columns on the resolved names.
    file_infos = []  # list of dicts with resolved schema info

    for path in valid_paths:
        header_df = pd.read_csv(path, nrows=0, low_memory=False)
        # Run full normalization with collision resolution on header
        resolved_df, mapping, warnings = normalize_all_columns(header_df)
        resolved_cols = list(resolved_df.columns)  # preserves order

        # Detect label column from resolved names
        detected_label = None
        for candidate in config.EDGE_LABEL_CANDIDATES:
            if candidate in resolved_cols:
                detected_label = candidate
                break

        # Detect attack_type column from resolved names
        detected_attack_type = None
        for candidate in config.EDGE_ATTACK_TYPE_CANDIDATES:
            if candidate in resolved_cols:
                detected_attack_type = candidate
                break

        file_infos.append({
            "path": path,
            "resolved_cols": resolved_cols,
            "label_col": detected_label,
            "attack_type_col": detected_attack_type,
        })

    # Phase 2: Filter to files that have a recognized label column
    labeled_files = [info for info in file_infos if info["label_col"] is not None]

    if not labeled_files:
        available = file_infos[0]["resolved_cols"] if file_infos else []
        raise ValueError(
            f"No CSV file in data/raw/edge/ contains a recognized label column. "
            f"Expected one of: {config.EDGE_LABEL_CANDIDATES}. "
            f"Available resolved columns in {valid_paths[0]}: {available}"
        )

    # Phase 3: Single file — load and normalize
    if len(labeled_files) == 1:
        path = labeled_files[0]["path"]
        df = pd.read_csv(path, low_memory=False)
        df, _mapping, _warnings = normalize_all_columns(df)
        raw_meta = [{
            "path": path,
            "size": compute_file_size(path),
            "sha256": compute_file_sha256(path),
        }]
        return df, raw_meta

    # Phase 4: Multiple files — strict schema compatibility check
    # Resolved column lists must be identical (same names AND same order).
    reference = labeled_files[0]
    incompatible = []
    for other in labeled_files[1:]:
        if other["resolved_cols"] != reference["resolved_cols"]:
            incompatible.append((other["path"], "resolved column list differs (names or order)"))
        elif other["label_col"] != reference["label_col"]:
            incompatible.append((other["path"], f"label column differs: {other['label_col']} vs {reference['label_col']}"))
        elif other["attack_type_col"] != reference["attack_type_col"]:
            incompatible.append((other["path"], f"attack_type column differs: {other['attack_type_col']} vs {reference['attack_type_col']}"))

    if incompatible:
        details = "\n".join(f"  - {p}: {reason}" for p, reason in incompatible)
        raise ValueError(
            f"Multiple CSV files found with incompatible schemas:\n"
            f"  Reference: {reference['path']}\n"
            f"{details}\n"
            f"Please remove incompatible files or configure which file(s) to use."
        )

    # Phase 5: All compatible — load each, normalize columns, concatenate
    dfs = []
    raw_meta = []
    for info in labeled_files:
        path = info["path"]
        df = pd.read_csv(path, low_memory=False)
        df, _mapping, _warnings = normalize_all_columns(df)
        dfs.append(df)
        raw_meta.append({
            "path": path,
            "size": compute_file_size(path),
            "sha256": compute_file_sha256(path),
        })

    combined = pd.concat(dfs, ignore_index=True)
    return combined, raw_meta


# =============================================================================
# UNSW-NB15 download entry point
# =============================================================================


def main() -> int:
    config.ensure_dirs()
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    missing_targets = []
    for target in TARGETS:
        if target.path.exists():
            print(f"SKIP: {target.path} already exists.")
        else:
            missing_targets.append(target)

    failure_reason = attempt_official_download(missing_targets)
    if failure_reason:
        print_manual_download_instructions(failure_reason)

    results = [validate_file(target) for target in TARGETS]
    print_validation_details(results)
    print_summary(results)

    success = all(
        result.readable
        and result.has_label
        and result.has_attack_cat
        and result.row_count_ok
        for result in results
    )
    if success:
        print("\nPASS: Official UNSW-NB15 train/test file validation passed.")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

