"""Resilient public API ingestion with timeouts, retries, validation, and atomic caching."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from engine.config import (
    FETCH_END_DATE,
    FETCH_START_DATE,
    RAW_DIR,
    RAW_EFFR_PATH,
    RAW_ESTR_PATH,
    RAW_EXR_PATH,
    SOURCE_URLS,
)

USER_AGENT = "hedge-clock-analytics/0.1 (research; reproducible local snapshot)"
REQUEST_TIMEOUT = httpx.Timeout(30.0, connect=15.0)
MAX_RETRIES = 3


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def _fetch_url(url: str) -> bytes:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
                response = client.get(url, headers=headers)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {response.status_code} for {url}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            if not response.content:
                raise ValueError(f"Empty response body from {url}")
            return response.content
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url} after {MAX_RETRIES} attempts: {last_exc}")


def _validate_ecb_csv(raw_bytes: bytes, expected_key: str, min_rows: int = 500) -> int:
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    required_cols = {"KEY", "TIME_PERIOD", "OBS_VALUE"}
    if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
        raise ValueError(f"ECB CSV missing required columns {required_cols}: {reader.fieldnames}")
    count = 0
    for row in reader:
        if row["KEY"] != expected_key:
            raise ValueError(f"Unexpected ECB series key {row['KEY']!r}, expected {expected_key!r}")
        if row["OBS_VALUE"] not in ("", None):
            val = float(row["OBS_VALUE"])
            if val < -50 or val > 100:
                raise ValueError(f"Out-of-range ECB OBS_VALUE {val} on {row['TIME_PERIOD']}")
            count += 1
    if count < min_rows:
        raise ValueError(f"ECB series {expected_key} returned only {count} rows (< {min_rows})")
    return count


def _validate_effr_json(raw_bytes: bytes, min_rows: int = 500) -> int:
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict) or "refRates" not in payload:
        raise ValueError("NY Fed EFFR JSON missing 'refRates' key")
    records = payload["refRates"]
    if not isinstance(records, list) or len(records) < min_rows:
        raise ValueError(f"NY Fed EFFR returned only {len(records)} rows (< {min_rows})")
    required_fields = {"effectiveDate", "type", "percentRate"}
    for rec in records:
        if not required_fields.issubset(rec.keys()):
            raise ValueError(f"EFFR record missing fields: {rec}")
        if rec["type"] != "EFFR":
            raise ValueError(f"Unexpected NY Fed rate type {rec['type']!r}")
        rate = float(rec["percentRate"])
        if not (-2.0 <= rate <= 25.0):
            raise ValueError(f"Out-of-range EFFR percentRate {rate} on {rec['effectiveDate']}")
    return len(records)


def fetch_or_load_raw(force_refresh: bool = False) -> dict[str, dict[str, object]]:
    """Fetch raw ECB EXR, ECB €STR, and NY Fed EFFR series, validating and caching in data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fetch_time = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta: dict[str, dict[str, object]] = {}

    specs = [
        (
            "ecb_exr",
            RAW_EXR_PATH,
            SOURCE_URLS["ecb_exr"],
            lambda b: _validate_ecb_csv(b, "EXR.D.USD.EUR.SP00.A"),
        ),
        (
            "ecb_estr",
            RAW_ESTR_PATH,
            SOURCE_URLS["ecb_estr"],
            lambda b: _validate_ecb_csv(b, "EST.B.EU000A2X2A25.WT"),
        ),
        (
            "nyfed_effr",
            RAW_EFFR_PATH,
            SOURCE_URLS["nyfed_effr"],
            _validate_effr_json,
        ),
    ]

    for key, path, url, validator in specs:
        if not force_refresh and path.exists() and path.stat().st_size > 0:
            raw_bytes = path.read_bytes()
            count = validator(raw_bytes)
            source_mode = "cached_raw"
        else:
            raw_bytes = _fetch_url(url)
            count = validator(raw_bytes)
            _atomic_write_bytes(path, raw_bytes)
            source_mode = "live_fetch"

        meta[key] = {
            "url": url,
            "raw_file": path.relative_to(path.parent.parent.parent).as_posix(),
            "bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
            "obs_count": count,
            "mode": source_mode,
            "retrieved_utc": fetch_time,
            "requested_start": FETCH_START_DATE,
            "requested_end": FETCH_END_DATE,
        }

    return meta
