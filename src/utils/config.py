"""YAML config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

try:
    import yaml  # type: ignore
except ImportError as e:  # pragma: no cover
    yaml = None  # type: ignore
    _YAML_IMPORT_ERROR = e
else:
    _YAML_IMPORT_ERROR = None


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file as a nested dict.

    Args:
        path: Path to a ``.yaml`` or ``.yml`` file.

    Returns:
        Parsed config dict.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If PyYAML is not installed.
        ValueError: If the file is empty.
    """
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required for load_config. Install with `pip install pyyaml`."
        ) from _YAML_IMPORT_ERROR

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config not found: {p}")

    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        raise ValueError(f"Config file is empty: {p}")
    if not isinstance(data, dict):
        raise ValueError(f"Config top-level must be a mapping; got {type(data).__name__}")
    return data
