"""Build and exercise the distribution using the prepared development environment."""

from __future__ import annotations

import subprocess
import sys
from contextlib import chdir, redirect_stdout
from importlib import metadata, resources
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def check_installed(target: Path) -> None:
    sys.path.insert(0, str(target))
    import gnn_chess
    from gnn_chess.gnn.spec import repository_root, verified_parser
    from gnn_chess.models import load, model_names

    package = metadata.distribution("gnn-chess")
    imported = Path(gnn_chess.__file__).resolve()
    if (
        not imported.is_relative_to(target)
        or Path(package.locate_file("gnn_chess/__init__.py")).resolve() != imported
        or repository_root() is not None
    ):
        raise RuntimeError(f"expected the installed wheel, imported {imported}")
    if package.version != gnn_chess.__version__:
        raise RuntimeError("distribution metadata and package version disagree")

    identity = verified_parser()
    for name in model_names():
        load(name)

    web = resources.files("gnn_chess.dashboard").joinpath("web")
    for asset in ("index.html", "app.js", "app.css", "favicon.svg"):
        if not web.joinpath(asset).read_bytes():
            raise RuntimeError(f"empty dashboard asset: {asset}")

    (entry,) = package.entry_points.select(group="console_scripts", name="gnn-chess")
    cli = entry.load()
    if cli(["generate", "--check"]):
        raise RuntimeError("installed models failed the generation check")
    output = StringIO()
    with redirect_stdout(output):
        result = cli(["perft", "--depth", "2"])
    if result or output.getvalue().strip() != "400":
        raise RuntimeError("installed perft command did not report 400 positions")
    print(
        f"Installed {package.version}: {len(model_names())} models, pinned GNN {identity.version}"
    )


def main() -> None:
    with TemporaryDirectory(prefix="gnn-chess-package-") as directory:
        root = Path(directory).resolve()
        dist = root / "dist"
        target = root / "installed"
        subprocess.run(["uv", "build", "--offline", "--out-dir", str(dist)], cwd=ROOT, check=True)
        (wheel,) = dist.glob("*.whl")
        (archive,) = dist.glob("*.tar.gz")
        print(f"Checking {wheel.name}, built from {archive.name}", flush=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "--no-deps",
                "--python",
                sys.executable,
                "--target",
                str(target),
                str(wheel),
            ],
            cwd=root,
            check=True,
        )
        with chdir(root):
            check_installed(target)


if __name__ == "__main__":
    main()
