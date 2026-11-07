"""YAML config loading and merging into a typed, attribute-accessible object.

Supports two layouts:

1. A composed top-level file with a Hydra-style ``defaults:`` list naming sibling
   YAML files (``data``, ``model``, ``train``) in the *same directory*.
2. A single flat file that already contains top-level ``data:`` / ``model:`` /
   ``train:`` keys.

The result is a :class:`Config` supporting attribute access at arbitrary depth
(``cfg.train.optimizer.betas``) and a lossless round-trip back to a plain dict
(:meth:`Config.to_dict`) for logging the resolved config to W&B.

Everything is config-driven per ``CLAUDE.md`` §3: module code reads hyperparameters,
paths, and column names from the loaded config rather than hardcoding them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Sections every resolved config must contain. ``eval``, ``registry`` and ``app`` are composed by
# ``default.yaml`` too but are optional here: only the code that uses them reads them.
_KNOWN_SECTIONS: tuple[str, ...] = ("data", "model", "train")


class Config:
    """Recursive, read-only wrapper giving attribute access to nested config.

    Any mapping value becomes a nested :class:`Config`; lists are preserved with any
    dict elements wrapped. Use :meth:`to_dict` to recover a plain, JSON-serializable
    dict (e.g. for ``wandb.config``).
    """

    def __init__(self, data: dict[str, Any]) -> None:
        # Store wrapped values directly on the instance dict so attribute access works.
        for key, value in data.items():
            object.__setattr__(self, key, _wrap(value))

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError(
            "Config is read-only; edit the YAML and reload instead of mutating attributes."
        )

    def __getattr__(self, name: str) -> Any:
        # Only invoked when normal attribute lookup fails; give a clear, named error.
        raise AttributeError(f"Config has no key '{name}'")

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Config):
            return self.to_dict() == other.to_dict()
        return NotImplemented

    def get(self, key: str, default: Any = None) -> Any:
        """Return ``self.key`` if present, else ``default`` (dict-style access)."""
        return self.__dict__.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Recursively convert back to a plain dict (lossless round-trip)."""
        return {key: _unwrap(value) for key, value in self.__dict__.items()}

    def __repr__(self) -> str:
        return f"Config({self.to_dict()!r})"


def _wrap(value: Any) -> Any:
    """Wrap dicts as :class:`Config` and recurse into lists; leave scalars untouched."""
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _unwrap(value: Any) -> Any:
    """Inverse of :func:`_wrap`: turn nested :class:`Config`/lists back into plain data."""
    if isinstance(value, Config):
        return value.to_dict()
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins on leaf conflicts)."""
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def merge_config(base: Config | dict[str, Any], override: Config | dict[str, Any]) -> Config:
    """Return a new :class:`Config`: ``base`` with ``override`` deep-merged on top.

    Used to derive a variant of a config section (e.g. faster in-training evaluation settings
    layered over ``eval.downstream``) without mutating the read-only original.
    """
    as_dict = lambda c: c.to_dict() if isinstance(c, Config) else dict(c)
    return Config(_deep_merge(as_dict(base), as_dict(override)))


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a single YAML file, requiring a mapping at the top level."""
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        # ValueError, not TypeError: the file's content is malformed, not an argument's type.
        got = type(loaded).__name__
        raise ValueError(f"Expected a mapping at the top of {path}, got {got}.")  # noqa: TRY004
    return loaded


def _defaults_entry_name(entry: Any) -> str:
    """Normalize a ``defaults`` entry into a bare section name.

    Accepts ``"data"`` (plain string), ``"group: data"`` (string with group), and
    ``{"data": None}`` (single-key mapping, Hydra's list-of-dicts form).
    """
    if isinstance(entry, str):
        return entry.split(":")[-1].strip() if ":" in entry else entry.strip()
    if isinstance(entry, dict) and len(entry) == 1:
        return next(iter(entry))
    raise ValueError(f"Unsupported defaults entry: {entry!r}")


def _resolve_raw(path: Path) -> dict[str, Any]:
    """Read ``path`` and, if it uses a ``defaults:`` list, merge sibling section files.

    Inline keys in ``path`` are merged *last* so a flat file, or a ``default.yaml`` that
    overrides a couple of values alongside its ``defaults:`` list, both behave correctly.
    """
    raw = _load_yaml(path)
    defaults = raw.pop("defaults", None)
    merged: dict[str, Any] = {}

    if defaults is not None:
        if not isinstance(defaults, list):
            raise ValueError(f"'defaults' in {path} must be a list, got {type(defaults).__name__}.")
        for entry in defaults:
            name = _defaults_entry_name(entry)
            sibling = path.parent / f"{name}.yaml"
            if not sibling.is_file():
                raise FileNotFoundError(
                    f"defaults entry '{name}' in {path} -> missing sibling file {sibling}."
                )
            merged = _deep_merge(merged, _load_yaml(sibling))

    # Inline sections (flat layout, or overrides next to a defaults list) take precedence.
    return _deep_merge(merged, raw)


def _validate(cfg: Config) -> None:
    """Enforce cross-section invariants that would otherwise fail silently at train time."""
    for section in _KNOWN_SECTIONS:
        if section not in cfg:
            raise ValueError(f"Resolved config is missing required section '{section}'.")

    cond_dim = cfg.model.cond_dim
    property_columns = cfg.data.property_columns
    if cond_dim != len(property_columns):
        raise ValueError(
            "Config mismatch: model.cond_dim="
            f"{cond_dim} but len(data.property_columns)={len(property_columns)} "
            f"({property_columns}). These must be equal — the conditioning dimension is "
            "derived from the property columns."
        )


def load_config(path: str | Path) -> Config:
    """Load, merge, validate, and wrap a YAML config.

    Args:
        path: Path to the top-level YAML (a composed ``default.yaml`` or a flat file).

    Returns:
        A :class:`Config` with attribute access at any depth. ``cfg.to_dict()`` yields
        the resolved plain dict for logging.

    Raises:
        FileNotFoundError: ``path`` does not exist, or a ``defaults`` sibling is missing.
        ValueError: Malformed YAML structure, a missing required section, or
            ``model.cond_dim != len(data.property_columns)``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = Config(_resolve_raw(path))
    _validate(cfg)
    return cfg


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Return ``cfg`` with command-line ``KEY=VALUE`` overrides applied (``cfg`` is unchanged).

    Keys are dotted paths (``train.seed=3``); values are parsed as YAML, so ``3`` is an int,
    ``null`` is None and ``[1, 2]`` is a list. Only keys that already exist can be set, so a
    typo fails loudly instead of being silently ignored. The result is re-validated.

    Raises:
        ValueError: A malformed override, an unknown key, or an invalid resulting config.
    """
    if not overrides:
        return cfg
    data = cfg.to_dict()
    for item in overrides:
        key, sep, raw = item.partition("=")
        parts = key.strip().split(".")
        if not sep or not all(parts):
            raise ValueError(f"Override must look like 'section.key=value', got '{item}'.")
        node: Any = data
        for depth, part in enumerate(parts):
            if not isinstance(node, dict) or part not in node:
                known = ".".join(parts[:depth]) or "<top level>"
                raise ValueError(f"Unknown config key '{key}' ('{part}' is not under {known}).")
            if depth < len(parts) - 1:
                node = node[part]
        node[parts[-1]] = yaml.safe_load(raw)
    result = Config(data)
    _validate(result)
    return result
