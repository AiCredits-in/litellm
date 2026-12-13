import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

from maturin import (
    build_editable as build_editable,
)
from maturin import (
    build_wheel as build_wheel,
)
from maturin import (
    get_requires_for_build_editable as get_requires_for_build_editable,
)
from maturin import (
    get_requires_for_build_sdist as get_requires_for_build_sdist,
)
from maturin import (
    get_requires_for_build_wheel as get_requires_for_build_wheel,
)
from maturin import (
    prepare_metadata_for_build_editable as prepare_metadata_for_build_editable,
)
from maturin import (
    prepare_metadata_for_build_wheel as prepare_metadata_for_build_wheel,
)

PACKAGE: Final = Path(__file__).resolve().parent
ROOT: Final = PACKAGE.parents[2]


def build_sdist(sdist_directory: str, config_settings: Mapping[str, str | list[str]] | None = None) -> str:
    with TemporaryDirectory(prefix="litellm-runtime-") as directory:
        stage: Final = Path(directory)
        crates: Final = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "litellm/rust/crates"], cwd=ROOT, text=True
        ).split("\0")
        for name in (
            "LICENSE",
            "model_prices_and_context_window.json",
            "litellm/rust/Cargo.toml",
            "litellm/rust/Cargo.lock",
            "litellm/rust/rust-toolchain.toml",
            "litellm/rust/.cargo/config.toml",
            *filter(None, crates),
        ):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, stage / name)
        (stage / "litellm_runtime").mkdir()
        shutil.copyfile(PACKAGE / "litellm_runtime/__init__.py", stage / "litellm_runtime/__init__.py")
        template: Final = (PACKAGE / "pyproject.toml").read_text().partition("[tool.uv]")[0]
        manifest: Final = template.replace("../../rust/", "litellm/rust/").replace(
            'build-backend = "runtime_backend"\nbackend-path = ["."]', 'build-backend = "maturin"'
        )
        (stage / "pyproject.toml").write_text(manifest)
        subprocess.run(["maturin", "sdist", "--out", "dist"], cwd=stage, check=True)
        (archive,) = (stage / "dist").glob("*.tar.gz")
        shutil.move(archive, Path(sdist_directory) / archive.name)
        return archive.name
