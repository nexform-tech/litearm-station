"""Settings for the LiteArm upper-computer inference communication layer.

Everything is read from environment variables (with loopback defaults for the local
platform demo) so the same code works for MuJoCo simulation and, later, the real arm.
The station config/credentials module maps ``LITEARM_*`` values onto these fields.

Environment variables
---------------------
DREAM_GATEWAY_URL / DREAM_API_URL / DREAM_DATA_URL
    All point at the inference data plane (default ``http://127.0.0.1:8080``).
    ``LITEARM_GATEWAY_URL`` / ``LITEARM_API_URL`` / ``LITEARM_DATA_URL`` are accepted
    as fallbacks so the station credentials file can drive the same client.
DREAM_API_KEY (fallback: LITEARM_API_KEY)
    Platform API key (required for the platform backend).
LITEARM_CHECKPOINT
    Platform checkpoint id (default ``local/litearm-pingpong-v3-7750``).
LITEARM_POLICY_TIMEOUT_MS
    Per-request timeout passed to the client (default 2000 ms).
LITEARM_POLICY_RETRIES
    Retries for retryable errors inside one ``__call__`` (default 2).
LITEARM_DEADLINE_MS
    RTT budget used for deadline-miss accounting (default 20 ms).
LITEARM_DREAM_CLIENT_PATH
    Optional site-packages directory that holds the ``dream`` package when it is not
    installed in the current interpreter. When unset, nearby inference virtualenvs
    are searched relative to this package and the working directory.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_CHECKPOINT = "local/litearm-pingpong-v3-7750"

_PROXY_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy",
)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _env_first(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def clear_proxies() -> None:
    """Loopback services must not go through an HTTP proxy."""
    for name in _PROXY_VARS:
        os.environ.pop(name, None)
    no_proxy = os.environ.get("NO_PROXY", "")
    hosts = [h.strip() for h in no_proxy.split(",") if h.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in hosts:
            hosts.append(host)
    os.environ["NO_PROXY"] = ",".join(hosts)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]


def _site_packages_candidates() -> list[Path]:
    """Locate site-packages directories that may contain the ``dream`` package.

    No absolute user/project paths are hard-coded: callers can set
    ``LITEARM_DREAM_CLIENT_PATH`` or ``LITEARM_REPO_ROOT``; otherwise the usual
    repository layout is discovered relative to this file and the working directory.
    """
    candidates: list[Path] = []
    explicit = os.environ.get("LITEARM_DREAM_CLIENT_PATH", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())

    roots: list[Path] = []
    repo_root = os.environ.get("LITEARM_REPO_ROOT", "").strip()
    if repo_root:
        roots.append(Path(repo_root).expanduser())
    here = Path(__file__).resolve()
    roots.extend(here.parents)
    roots.append(Path.cwd())
    roots.append(Path.cwd().parent)

    seen: set[Path] = set()
    for root in roots:
        for base in (root, root / "nexform-embodied-platform"):
            venv = base / "inference" / ".venv" / "lib"
            if not venv.is_dir():
                continue
            for site in sorted(venv.glob("python*/site-packages")):
                if site not in seen:
                    seen.add(site)
                    candidates.append(site)
    return candidates


def ensure_dream_importable() -> None:
    """Make ``dream`` (dreamlabs-client) importable without reinstalling it.

    dreamlabs-client is pure Python (stdlib + numpy), so appending the inference
    venv's site-packages to ``sys.path`` does not shadow the interpreter's numpy.
    """
    try:
        import dream  # noqa: F401
        return
    except ImportError:
        pass
    for candidate in _site_packages_candidates():
        if (candidate / "dream" / "__init__.py").is_file() and str(candidate) not in sys.path:
            sys.path.append(str(candidate))
            try:
                import dream  # noqa: F401
                return
            except ImportError:
                sys.path.remove(str(candidate))
    raise ImportError(
        "dreamlabs-client (module 'dream') is not importable; install it or set "
        "LITEARM_DREAM_CLIENT_PATH to a site-packages directory containing 'dream'"
    )


@dataclass
class Settings:
    gateway_url: str = DEFAULT_URL
    platform_url: str = DEFAULT_URL
    data_url: str = DEFAULT_URL
    api_key: str = ""
    checkpoint: str = DEFAULT_CHECKPOINT
    action_hz: float = 50.0
    execution_horizon: int = 1
    timeout_ms: int = 2000
    strict: bool = False
    retries: int = 2
    retry_backoff_s: float = 0.01
    deadline_ms: float = 20.0
    dummy_frame_key: str = "video.dummy"
    dummy_frame_b64: str = "aGVsbG8="

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = dict(
            gateway_url=_env_first("DREAM_GATEWAY_URL", "LITEARM_GATEWAY_URL", "LITEARM_API_URL") or DEFAULT_URL,
            platform_url=_env_first("DREAM_API_URL", "LITEARM_API_URL") or DEFAULT_URL,
            data_url=_env_first("DREAM_DATA_URL", "LITEARM_DATA_URL", "LITEARM_API_URL") or DEFAULT_URL,
            api_key=_env_first("DREAM_API_KEY", "LITEARM_API_KEY"),
            checkpoint=os.environ.get("LITEARM_CHECKPOINT", "").strip() or DEFAULT_CHECKPOINT,
            timeout_ms=_env_int("LITEARM_POLICY_TIMEOUT_MS", 2000),
            retries=_env_int("LITEARM_POLICY_RETRIES", 2),
            deadline_ms=_env_float("LITEARM_DEADLINE_MS", 20.0),
        )
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        return cls(**values)

    def apply_environment(self) -> None:
        """Export the DREAM_* variables the client reads, and clear proxies."""
        clear_proxies()
        os.environ["DREAM_GATEWAY_URL"] = self.gateway_url
        os.environ["DREAM_API_URL"] = self.platform_url
        os.environ["DREAM_DATA_URL"] = self.data_url
        if self.api_key:
            os.environ["DREAM_API_KEY"] = self.api_key
