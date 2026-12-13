"""LiteLLM Rust bridge package."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Final

from litellm._version import version as _sdk_version
from litellm.rust_bridge.configuration import rust

_INSTALL: Final = (
    "uv sync --frozen" if _sdk_version == "unknown" else f"python -m pip install litellm-runtime==={_sdk_version}"
)

if TYPE_CHECKING:
    from . import _rust as _rust
else:
    try:
        _installed: Final = version("litellm-runtime")
    except PackageNotFoundError as exc:
        raise ImportError(f"Missing LiteLLM runtime. Run '{_INSTALL}'.") from exc

    if _sdk_version not in ("unknown", _installed):
        raise ImportError(f"Incompatible litellm-runtime {_installed}. Run '{_INSTALL}'.")

    _rust: Final = import_module("litellm_runtime._rust")
    __path__ = [*import_module("litellm_runtime").__path__, *__path__]
    sys.modules[f"{__name__}._rust"] = _rust

__all__ = ["rust"]
