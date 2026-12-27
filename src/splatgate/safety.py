"""Path traversal & symlink guards, bounded reads/gzip decompression, create-only outputs, and redaction."""

from __future__ import annotations

from functools import lru_cache
import os
import re
import stat
import zlib
from pathlib import Path
from typing import Any

from splatgate.errors import UnableError

DEFAULT_MAX_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB default cap for 3DGS assets
DEFAULT_MAX_CONTRACT_BYTES = 1024 * 1024  # 1 MiB cap for contract JSON
MAX_DECOMPRESSED_RATIO = 12
MAX_DECOMPRESSED_FLOOR_BYTES = 64 * 1024 * 1024  # 64 MiB floor for valid compact SPZ files

_WIN_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

_HOST_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)[A-Za-z]:\\Users\\[^\\\s\"',;<>|]+"),
    re.compile(r"(?i)[A-Za-z]:/Users/[^/\s\"',;<>|]+"),
    re.compile(r"/Users/[^/\s\"',;<>|]+"),
    re.compile(r"/home/[^/\s\"',;<>|]+"),
)

_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"github_pat_[A-Za-z0-9_]{6,}|"
    r"gh[pousr]_[A-Za-z0-9_]{6,}|"
    r"sk-[A-Za-z0-9._-]{6,}|"
    r"AKIA[0-9A-Z]{8,}|"
    r"ASIA[0-9A-Z]{8,}|"
    r"AIza[0-9A-Za-z_-]{8,}|"
    r"xox[baprs]-[0-9A-Za-z-]{6,}"
    r")(?![A-Za-z0-9_-])"
)


@lru_cache(maxsize=1)
def _runtime_home_variants() -> tuple[str, ...]:
    """Return concrete non-root home directory strings for runtime redaction."""
    try:
        home = Path.home()
    except RuntimeError:
        return ()
    variants: list[str] = []
    for candidate in (str(home), home.as_posix()):
        cleaned = candidate.rstrip("\\/")
        if len(cleaned) >= 4 and cleaned not in variants:
            variants.append(cleaned)
    return tuple(variants)


def redact_host_paths(text: str) -> str:
    """Replace OS user home paths (`C:\\Users\\*`, `D:/Users/*`, `/Users/*`, `/home/*`) with `<USER_HOME>`."""
    out = text
    for home_str in _runtime_home_variants():
        if home_str in out:
            out = out.replace(home_str, "<USER_HOME>")
    for pattern in _HOST_PATH_PATTERNS:
        out = pattern.sub("<USER_HOME>", out)
    return out


def scrub_secrets(text: str) -> str:
    """Replace recognized secret prefixes (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`, `xoxb-`) with `<REDACTED_SECRET>`."""
    if len(text) < 8:
        return text
    return _SECRET_PREFIX_RE.sub("<REDACTED_SECRET>", text)


def redact_text(text: str, scrub_secret_tokens: bool = True) -> str:
    """Deterministically redact host user paths and secret tokens from a string."""
    out = redact_host_paths(text)
    if scrub_secret_tokens:
        out = scrub_secrets(out)
    return out


def redact_data(value: Any, scrub_secret_tokens: bool = True) -> Any:
    """Recursively redact strings in JSON-compatible Python data structures."""
    if isinstance(value, str):
        return redact_text(value, scrub_secret_tokens=scrub_secret_tokens)
    if isinstance(value, list):
        return [redact_data(item, scrub_secret_tokens=scrub_secret_tokens) for item in value]
    if isinstance(value, dict):
        return {
            (redact_text(k, scrub_secret_tokens=scrub_secret_tokens) if isinstance(k, str) else k): redact_data(
                v, scrub_secret_tokens=scrub_secret_tokens
            )
            for k, v in value.items()
        }
    return value


def format_display_path(path: Path | str) -> str:
    """Format a path safely for CLI output and reports with host-path & secret redaction."""
    raw = path.as_posix() if isinstance(path, Path) else str(path).replace("\\", "/")
    return redact_text(raw, scrub_secret_tokens=True)


def is_symlink_or_reparse_point(path: Path) -> bool:
    """Return True if path is a POSIX symlink or Windows reparse point/junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _WIN_REPARSE_ATTR)


def reject_path_traversal(raw_path: str | Path, label: str = "path") -> Path:
    """Reject null bytes and explicit `..` traversal components before touching the filesystem."""
    text = str(raw_path)
    if not text or "\x00" in text:
        raise UnableError("E_PATH_TRAVERSAL", f"Invalid empty or NUL-containing {label}.")
    # Split on both POSIX and Windows separators to catch cross-platform traversal strings
    segments = [seg for seg in re.split(r"[\\/]+", text) if seg]
    if ".." in segments:
        raise UnableError(
            "E_PATH_TRAVERSAL",
            f"Refusing path traversal (`..`) in {label}: {format_display_path(text)}",
        )
    return Path(text)


def check_not_symlink(path: Path, label: str = "path") -> None:
    """Reject symlinks and Windows reparse points/junctions explicitly."""
    if is_symlink_or_reparse_point(path):
        raise UnableError(
            "E_SYMLINK_REJECTED",
            f"Refusing symlink or reparse point for {label}: {format_display_path(path)}",
        )


def check_no_symlink_in_ancestors(path: Path, root: Path | None = None, label: str = "path") -> None:
    """Verify path itself and (if root is given) every intermediate segment inside root is not a symlink."""
    check_not_symlink(path, label=label)
    if root is None:
        return
    if not is_within_root(path, root):
        raise UnableError(
            "E_PATH_TRAVERSAL",
            f"Refusing {label} escaping allowed root: {format_display_path(path)}",
        )


def is_within_root(path: Path, root: Path) -> bool:
    """Return True if path stays strictly inside root with no symlink/reparse escape."""
    abs_root = Path(os.path.abspath(str(root)))
    abs_path = Path(os.path.abspath(str(path)))
    norm_root = os.path.normcase(str(abs_root))
    norm_path = os.path.normcase(str(abs_path))
    try:
        if os.path.commonpath([norm_root, norm_path]) != norm_root:
            return False
    except ValueError:
        return False

    rel = Path(os.path.relpath(str(abs_path), str(abs_root)))
    if rel.parts and rel.parts[0] == "..":
        return False

    cur = abs_root
    for part in rel.parts:
        if part == ".":
            continue
        cur = cur / part
        if is_symlink_or_reparse_point(cur):
            return False
    return True


def read_bytes_bounded(
    raw_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    root: Path | None = None,
    label: str = "input asset",
) -> tuple[Path, bytes]:
    """Validate and read a regular, non-symlink file strictly bounded by max_bytes."""
    if max_bytes <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-file-bytes must be positive, got {max_bytes}.")

    path = reject_path_traversal(raw_path, label=label)
    check_not_symlink(path, label=label)

    if root is not None and not is_within_root(path, root):
        raise UnableError(
            "E_PATH_TRAVERSAL",
            f"Refusing {label} outside root boundary: {format_display_path(path)}",
        )

    if not os.path.lexists(path):
        raise UnableError("E_FILE_NOT_FOUND", f"Missing {label}: {format_display_path(path)}")

    try:
        st = os.lstat(path)
    except OSError as exc:
        raise UnableError("E_FILE_UNREADABLE", f"Cannot stat {label} {format_display_path(path)}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _WIN_REPARSE_ATTR):
        raise UnableError(
            "E_SYMLINK_REJECTED",
            f"Refusing symlink or reparse point for {label}: {format_display_path(path)}",
        )

    if not stat.S_ISREG(st.st_mode):
        raise UnableError("E_NOT_A_FILE", f"Expected a regular file for {label}: {format_display_path(path)}")

    if st.st_size > max_bytes:
        raise UnableError(
            "E_FILE_TOO_LARGE",
            f"{label} exceeds --max-file-bytes ({st.st_size} > {max_bytes} bytes): {format_display_path(path)}",
        )

    try:
        chunks: list[bytes] = []
        total = 0
        chunk_size = min(1024 * 1024, max_bytes + 1)
        with open(path, "rb") as handle:
            while True:
                remaining = (max_bytes + 1) - total
                if remaining <= 0:
                    break
                block = handle.read(min(chunk_size, remaining))
                if not block:
                    break
                chunks.append(block)
                total += len(block)
                if total > max_bytes:
                    raise UnableError(
                        "E_FILE_TOO_LARGE",
                        f"{label} exceeds --max-file-bytes ({max_bytes} bytes): {format_display_path(path)}",
                    )
        data = b"".join(chunks)
    except UnableError:
        raise
    except OSError as exc:
        raise UnableError("E_FILE_UNREADABLE", f"Cannot read {label} {format_display_path(path)}: {exc}") from exc

    return path, data


def decompress_gzip_bounded(data: bytes, *, max_decompressed_bytes: int) -> bytes:
    """Safely decompress a gzip stream with a hard upper bound to block gzip bombs."""
    if len(data) < 18 or data[:2] != b"\x1f\x8b":
        raise UnableError("E_CORRUPT_SPZ", "Invalid SPZ container: missing gzip magic header (0x1f 0x8b).")
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = decompressor.decompress(data, max_decompressed_bytes + 1)
        if len(out) > max_decompressed_bytes or decompressor.unconsumed_tail:
            raise UnableError(
                "E_DECOMPRESSED_TOO_LARGE",
                f"Decompressed SPZ payload exceeds safety bound ({max_decompressed_bytes} bytes).",
            )
        tail = decompressor.flush()
    except zlib.error as exc:
        raise UnableError("E_CORRUPT_SPZ", f"Corrupt gzip stream in SPZ asset: {exc}") from exc

    if len(out) + len(tail) > max_decompressed_bytes:
        raise UnableError(
            "E_DECOMPRESSED_TOO_LARGE",
            f"Decompressed SPZ payload exceeds safety bound ({max_decompressed_bytes} bytes).",
        )
    return out + tail


def check_safe_parent(path: Path, label: str = "output") -> None:
    """Ensure the immediate parent is not a symlink/reparse point and not an existing file."""
    parent = path.parent
    if is_symlink_or_reparse_point(parent):
        raise UnableError(
            "E_SYMLINK_REJECTED",
            f"Refusing symlink or reparse point parent directory for {label}: {format_display_path(parent)}",
        )
    if parent.exists() and not parent.is_dir():
        raise UnableError(
            "E_OUTPUT_PARENT_INVALID",
            f"Output parent exists and is not a directory: {format_display_path(parent)}",
        )


def create_output_dir(raw_path: str | Path) -> Path:
    """Create a brand-new output directory; refuses traversal, symlinks, or any existing path."""
    path = reject_path_traversal(raw_path, label="output directory")
    check_not_symlink(path, label="output directory")
    check_safe_parent(path, label="output directory")
    if os.path.lexists(path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to write into existing output path: {format_display_path(path)}",
        )
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to write into existing output path: {format_display_path(path)}",
        ) from exc
    except OSError as exc:
        raise UnableError(
            "E_OUTPUT_CREATE_FAILED",
            f"Failed to create directory {format_display_path(path)}: {exc}",
        ) from exc
    return path


def write_create_only_bytes(path: Path, payload: bytes, *, label: str = "output file") -> Path:
    """Atomically create a brand-new binary file; refuses traversal, symlinks, or existing paths."""
    check_not_symlink(path, label=label)
    check_safe_parent(path, label=label)

    if os.path.lexists(path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing {label}: {format_display_path(path)}",
        )

    if not path.parent.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise UnableError(
                "E_OUTPUT_CREATE_FAILED",
                f"Failed to create parent directory {format_display_path(path.parent)}: {exc}",
            ) from exc

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing {label}: {format_display_path(path)}",
        ) from exc
    except OSError as exc:
        raise UnableError(
            "E_OUTPUT_WRITE_FAILED",
            f"Failed to create {format_display_path(path)}: {exc}",
        ) from exc

    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    except OSError as exc:
        raise UnableError(
            "E_OUTPUT_WRITE_FAILED",
            f"Failed to write {format_display_path(path)}: {exc}",
        ) from exc

    return path


def write_create_only_file(path: Path, content: str) -> Path:
    """Write a brand-new UTF-8 file safely; refuses existing files and symlinks."""
    return write_create_only_bytes(path, content.encode("utf-8"), label="output file")
