from collections.abc import Mapping
from pathlib import Path
from typing import Final

import hatchling.build
from cli_package import PACKAGE_DIR, map_wheel
from hatchling.build import (
    build_sdist as build_sdist,
)
from hatchling.build import (
    get_requires_for_build_editable as get_requires_for_build_editable,
)
from hatchling.build import (
    get_requires_for_build_sdist as get_requires_for_build_sdist,
)
from hatchling.build import (
    get_requires_for_build_wheel as get_requires_for_build_wheel,
)
from hatchling.builders.wheel import WheelBuilder
from hatchling.metadata.core import load_toml

if hasattr(hatchling.build, "prepare_metadata_for_build_wheel"):
    prepare_metadata_for_build_wheel = hatchling.build.prepare_metadata_for_build_wheel


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    filename: Final = hatchling.build.build_wheel(wheel_directory, config_settings, metadata_directory)
    map_wheel(Path(wheel_directory) / filename)
    return filename


def build_editable(
    wheel_directory: str,
    config_settings: Mapping[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    root: Final = Path.cwd()
    runtime: Final = root / "litellm/packaging/litellm-runtime"
    config: Final = load_toml(str(root / "pyproject.toml"))
    project: Final = config["project"]
    dependencies: Final = [
        f"litellm-runtime @ {runtime.as_uri()}"
        if dep.startswith("litellm-runtime==") and (runtime / "pyproject.toml").is_file()
        else dep
        for dep in project["dependencies"]
    ]
    builder: Final = WheelBuilder(str(root), config={**config, "project": {**project, "dependencies": dependencies}})
    wheel: Final = Path(next(builder.build(directory=wheel_directory, versions=["editable"])))
    map_wheel(wheel, source=root / PACKAGE_DIR)
    return wheel.name
