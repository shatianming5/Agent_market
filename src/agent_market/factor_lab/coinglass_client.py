"""Shared HTTPS gateway client for Coinglass / LSR endpoints."""
from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlsplit

import requests

from agent_market import paths as repo_paths

DEFAULT_COINGLASS_BASE_URL = "https://vip2.coinglass.site"
_CG_KEY_RE = re.compile(r"cg_[0-9a-zA-Z_]{10,}")
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
_VALID_EXPECT = frozenset({"code_zero", "success_true", "any_json"})


class CoinglassPermissionError(PermissionError):
    """Raised when the Coinglass gateway plan lacks permission (code=40300)."""


def redact_secrets(text: str, *, secret: str = "") -> str:
    """Scrub explicit gateway key and cg_* token patterns from text."""
    out = str(text or "")
    if secret:
        out = out.replace(secret, "[REDACTED]")
        if (encoded := quote(secret, safe="")) and encoded != secret:
            out = out.replace(encoded, "[REDACTED]")
    return _CG_KEY_RE.sub("[REDACTED]", out)


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw in lines:
        item = raw.strip()
        if not item or item.startswith("#") or "=" not in item:
            continue
        if item.lower().startswith("export "):
            item = item[7:].strip()
        key, val = (p.strip() for p in item.split("=", 1))
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            values.setdefault(key, val)
    return values


class CoinglassClient:
    """Authenticated HTTPS-only client for the Coinglass v4 / LSR gateway."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        session: Any = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
        env_path: Path | None = None,
    ) -> None:
        dotenv_vals = _read_dotenv(Path(env_path) if env_path is not None else (repo_paths.REPO_ROOT / ".env"))
        resolved_key = (
            (api_key or "").strip()
            or (os.environ.get("COINGLASS_API_KEY") or "").strip()
            or (dotenv_vals.get("COINGLASS_API_KEY") or "").strip()
        )
        if not resolved_key:
            raise RuntimeError("Missing COINGLASS_API_KEY")
        self._api_key = resolved_key

        raw_base = (
            (base_url or "").strip()
            or (os.environ.get("COINGLASS_BASE_URL") or "").strip()
            or (dotenv_vals.get("COINGLASS_BASE_URL") or "").strip()
            or DEFAULT_COINGLASS_BASE_URL
        ).rstrip("/")
        parsed = urlsplit(raw_base)
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError(self.redact_secrets(f"Coinglass base_url must use https:// with a valid host: {raw_base!r}"))
        self.base_url = raw_base
        self._base_host, self._base_port = parsed.hostname.lower(), parsed.port
        self.timeout, self.max_retries = float(timeout), max(0, int(max_retries))
        self._sleep_fn = sleep_fn
        self._session = session if session is not None else requests.Session()

    def __repr__(self) -> str:
        return f"CoinglassClient(base_url={self.base_url!r}, api_key='***')"

    def redact_secrets(self, text: str) -> str:
        return redact_secrets(text, secret=self._api_key)

    def _build_url(self, path: str) -> str:
        rel = str(path or "").strip()
        if not rel:
            raise ValueError("Request path must not be empty")
        url = rel if ("://" in rel or rel.startswith("//")) else f"{self.base_url}/{rel.lstrip('/')}"
        target = urlsplit(url)
        if target.scheme.lower() != "https" or (target.hostname or "").lower() != self._base_host or target.port != self._base_port:
            raise ValueError(self.redact_secrets(f"Refusing cross-host or non-HTTPS request path: {rel!r}"))
        return url

    def get_json(
        self, path: str, params: Mapping[str, Any] | None = None, *, expect: str = "code_zero", if_none_match: str | None = None
    ) -> tuple[Any, dict[str, str]]:
        if expect not in _VALID_EXPECT:
            raise ValueError(f"Unsupported expect={expect!r}; expected one of {sorted(_VALID_EXPECT)}")
        url = self._build_url(path)
        clean_params = {str(k): v for k, v in params.items() if v is not None} if params else None
        headers = {"X-API-Key": self._api_key, "Accept": "application/json", "Accept-Encoding": "gzip"}
        if if_none_match:
            headers["If-None-Match"] = str(if_none_match)

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.get(
                    url, params=clean_params, headers=headers, timeout=self.timeout, allow_redirects=False, verify=True
                )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(self.redact_secrets(f"Coinglass request failed on {path}: {exc}")) from None
            lower_headers = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
            status = int(resp.status_code)
            if status == 304 and if_none_match:
                return None, lower_headers
            if status in _RETRYABLE_STATUSES:
                if attempt < self.max_retries:
                    delay = 2.0
                    ra = lower_headers.get("retry-after")
                    if ra is None:
                        try:
                            j = resp.json()
                            if isinstance(j, Mapping) and j.get("retry_after") is not None:
                                ra = j.get("retry_after")
                        except Exception:
                            ra = None
                    if ra is not None:
                        try:
                            if math.isfinite(val := float(ra)):
                                delay = min(max(val, 0.05), 30.0)
                        except (TypeError, ValueError):
                            pass
                    self._sleep_fn(delay)
                    continue
                body = self.redact_secrets(str(getattr(resp, "text", "") or "")[:200])
                raise RuntimeError(f"Coinglass HTTP {status} on {path} after {attempt + 1} attempts: {body}")
            if status != 200:
                body = self.redact_secrets(str(getattr(resp, "text", "") or "")[:200])
                raise RuntimeError(f"Coinglass HTTP {status} on {path}: {body}")
            try:
                payload = resp.json()
            except ValueError:
                body = self.redact_secrets(str(getattr(resp, "text", "") or "")[:200])
                raise RuntimeError(f"Invalid JSON from {path}: {body}") from None
            if isinstance(payload, Mapping) and str(payload.get("code")) == "40300":
                raise CoinglassPermissionError("Plan lacks permission for endpoint (code=40300)")
            if expect == "code_zero" and not (isinstance(payload, Mapping) and str(payload.get("code")) == "0"):
                raise RuntimeError(self.redact_secrets(f"Coinglass business error on {path}: {payload}"))
            if expect == "success_true" and not (isinstance(payload, Mapping) and payload.get("success") is True):
                raise RuntimeError(self.redact_secrets(f"Coinglass success!=True on {path}: {payload}"))
            if expect == "any_json" and not isinstance(payload, (Mapping, list)):
                raise RuntimeError(self.redact_secrets(f"Unexpected JSON root type on {path}: {type(payload).__name__}"))
            return payload, lower_headers
        raise RuntimeError(self.redact_secrets(f"Exhausted retries on {path}"))

    def account_status(self) -> dict[str, Any]:
        payload, _ = self.get_json("/api/gateway/account", expect="code_zero")
        if not isinstance(data := payload.get("data"), Mapping):
            raise RuntimeError(self.redact_secrets(f"Malformed account status data: {payload}"))
        return dict(data)
