from __future__ import annotations
#test_real_time.py
import importlib
import importlib.util
import sys
from pathlib import Path


SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
INFERENCE_DIR = SRC_ROOT / "8inference"
PACKAGE_NAME = "_inference8"


def _ensure_inference_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return

    init_path = INFERENCE_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        init_path,
        submodule_search_locations=[str(INFERENCE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the inference package from {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


def _load_inference_module():
    _ensure_inference_package()
    return importlib.import_module(f"{PACKAGE_NAME}.inference")


_INFERENCE = _load_inference_module()

for _name in getattr(_INFERENCE, "__all__", []):
    globals()[_name] = getattr(_INFERENCE, _name)

__all__ = list(getattr(_INFERENCE, "__all__", []))


if __name__ == "__main__":
    _INFERENCE.main()
