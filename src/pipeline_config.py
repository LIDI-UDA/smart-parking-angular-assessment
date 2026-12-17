from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from path_resolver import PROJECT_ROOT, WorkspacePaths


BUILTIN_DEFAULTS: dict[str, Any] = {
    "clustering": {
        "cars": {
            "dbscan": {
                "scale_x": 13.8,
                "scale_y": 155.0,
                "eps": 1.45,
                "min_samples": 35,
                "outlier_std_factor": 2.0,
            }
        },
        "plates": {
            "dbscan": {
                "eps": 75.0,  # aligned with config/defaults.yaml and with the manuscript (eps = 100 merges slots on Camera 2)
                "min_samples": 10,
            }
        },
    }
}

DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config" / "defaults.yaml"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise RuntimeError(f"The YAML {path} must contain a root mapping object.")

    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_pipeline_config(paths: WorkspacePaths) -> tuple[dict[str, Any], list[Path]]:
    config = deepcopy(BUILTIN_DEFAULTS)
    sources: list[Path] = []

    if DEFAULT_CONFIG_FILE.exists():
        config = _deep_merge(config, _read_yaml(DEFAULT_CONFIG_FILE))
        sources.append(DEFAULT_CONFIG_FILE)

    if paths.pipeline_config_file.exists():
        config = _deep_merge(config, _read_yaml(paths.pipeline_config_file))
        sources.append(paths.pipeline_config_file)

    return config, sources


def require_config_section(
    config: dict[str, Any],
    path: tuple[str, ...],
    source_label: str,
) -> dict[str, Any]:
    current: Any = config
    seen: list[str] = []
    for key in path:
        seen.append(key)
        if not isinstance(current, dict) or key not in current:
            raise RuntimeError(
                f"Missing section '{'.'.join(seen)}' in the configuration ({source_label})."
            )
        current = current[key]

    if not isinstance(current, dict):
        raise RuntimeError(
            f"The section '{'.'.join(path)}' must be a mapping in the configuration ({source_label})."
        )

    return current


def describe_config_sources(paths: WorkspacePaths, sources: list[Path]) -> str:
    if not sources:
        return (
            "Usando configuracion builtin por defecto. "
            f"No se encontro {DEFAULT_CONFIG_FILE} ni {paths.pipeline_config_file}."
        )

    lines = ["Configuration sources loaded:"]
    for path in sources:
        if path == DEFAULT_CONFIG_FILE:
            lines.append(f"  - project defaults: {path}")
        elif path == paths.pipeline_config_file:
            lines.append(f"  - workspace override: {path}")
        else:
            lines.append(f"  - {path}")

    if not paths.pipeline_config_file.exists():
        lines.append(
            f"  - no local override; you can create {paths.pipeline_config_file} for this dataset"
        )

    return "\n".join(lines)
