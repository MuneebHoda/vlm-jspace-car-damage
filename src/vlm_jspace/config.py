"""Strict, side-effect-free TOML configuration loading."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

Device: TypeAlias = Literal["auto", "cpu", "cuda"]
DType: TypeAlias = Literal["bfloat16", "float16", "float32"]
TokenPolicy: TypeAlias = Literal["closed_set", "label_free"]
PositionPolicy: TypeAlias = Literal["final_user", "image_tokens", "teacher_forced"]


class ConfigError(ValueError):
    """Raised when a configuration file violates the project schema."""


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    revision: str
    device: Device
    dtype: DType


@dataclass(frozen=True)
class CaptureConfig:
    source_layers: tuple[int, ...]
    target_layer: int
    token_policy: TokenPolicy
    position_policy: PositionPolicy


@dataclass(frozen=True)
class PathsConfig:
    cardd_root: Path | None
    model_cache: Path | None


@dataclass(frozen=True)
class RunConfig:
    seed: int
    artifact_root: Path


@dataclass(frozen=True)
class ResearchConfig:
    model: ModelConfig
    capture: CaptureConfig
    paths: PathsConfig
    run: RunConfig


def _table(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a TOML table")
    return cast(dict[str, Any], value)


def _only(table: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(table.keys() - allowed)
    if unknown:
        raise ConfigError(f"unknown {name} key(s): {', '.join(unknown)}")


def _string(table: Mapping[str, object], key: str, section: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return value


def _path(value: object, name: str, *, optional: bool = False) -> Path | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty path string")
    return Path(value).expanduser()


def _environment_path(
    environment: Mapping[str, str], variable: str, fallback: object, name: str, *, optional: bool
) -> Path | None:
    return _path(environment.get(variable, fallback), name, optional=optional)


def load_config(path: str | Path, *, environ: Mapping[str, str] | None = None) -> ResearchConfig:
    """Load and validate a research configuration without creating any paths."""
    config_path = Path(path)
    try:
        with config_path.open("rb") as file:
            raw = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot read configuration {config_path}: {exc}") from exc

    _only(raw, {"model", "capture", "paths", "run"}, "top-level")
    model = _table(raw.get("model"), "model")
    capture = _table(raw.get("capture"), "capture")
    paths = _table(raw.get("paths", {}), "paths")
    run = _table(raw.get("run"), "run")
    _only(model, {"id", "revision", "device", "dtype"}, "model")
    _only(
        capture,
        {"source_layers", "target_layer", "token_policy", "position_policy"},
        "capture",
    )
    _only(paths, {"cardd_root", "model_cache"}, "paths")
    _only(run, {"seed", "artifact_root"}, "run")

    device = _string(model, "device", "model")
    dtype = _string(model, "dtype", "model")
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("model.device must be one of: auto, cpu, cuda")
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise ConfigError("model.dtype must be one of: bfloat16, float16, float32")
    if device == "cpu" and dtype != "float32":
        raise ConfigError("model.device=cpu requires model.dtype=float32")

    source_layers = capture.get("source_layers")
    target_layer = capture.get("target_layer")
    if (
        not isinstance(source_layers, list)
        or not source_layers
        or any(isinstance(layer, bool) or not isinstance(layer, int) for layer in source_layers)
    ):
        raise ConfigError("capture.source_layers must be a non-empty integer array")
    if isinstance(target_layer, bool) or not isinstance(target_layer, int) or target_layer < 1:
        raise ConfigError("capture.target_layer must be a positive integer")
    if len(set(source_layers)) != len(source_layers):
        raise ConfigError("capture.source_layers must not contain duplicates")
    if any(layer < 0 or layer >= target_layer for layer in source_layers):
        raise ConfigError("each source layer must satisfy 0 <= source < target_layer")

    token_policy = _string(capture, "token_policy", "capture")
    position_policy = _string(capture, "position_policy", "capture")
    if token_policy not in {"closed_set", "label_free"}:
        raise ConfigError("capture.token_policy must be one of: closed_set, label_free")
    if position_policy not in {"final_user", "image_tokens", "teacher_forced"}:
        raise ConfigError(
            "capture.position_policy must be one of: final_user, image_tokens, teacher_forced"
        )

    seed = run.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError("run.seed must be a non-negative integer")

    environment = os.environ if environ is None else environ
    return ResearchConfig(
        model=ModelConfig(
            model_id=_string(model, "id", "model"),
            revision=_string(model, "revision", "model"),
            device=cast(Device, device),
            dtype=cast(DType, dtype),
        ),
        capture=CaptureConfig(
            source_layers=tuple(source_layers),
            target_layer=target_layer,
            token_policy=cast(TokenPolicy, token_policy),
            position_policy=cast(PositionPolicy, position_policy),
        ),
        paths=PathsConfig(
            cardd_root=_environment_path(
                environment,
                "CARDD_ROOT",
                paths.get("cardd_root"),
                "paths.cardd_root",
                optional=True,
            ),
            model_cache=_environment_path(
                environment, "HF_HOME", paths.get("model_cache"), "paths.model_cache", optional=True
            ),
        ),
        run=RunConfig(
            seed=seed,
            artifact_root=cast(
                Path,
                _environment_path(
                    environment,
                    "VLM_JSPACE_ARTIFACT_ROOT",
                    run.get("artifact_root"),
                    "run.artifact_root",
                    optional=False,
                ),
            ),
        ),
    )
