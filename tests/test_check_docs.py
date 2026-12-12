"""Exercise documentation validation after a manuscript render."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docs_check_skips_only_the_hydrated_manuscript(tmp_path: Path) -> None:
    script = tmp_path / "scripts" / "check_docs.py"
    script.parent.mkdir()
    shutil.copyfile(ROOT / "scripts" / script.name, script)
    index = tmp_path / "docs" / "README.md"
    index.parent.mkdir()
    index.write_text("# Documentation\n", encoding="utf-8")
    figure = tmp_path / "output" / "figures" / "example.png"
    figure.parent.mkdir(parents=True)
    figure.touch()
    source = tmp_path / "docs" / "manuscript" / "chapter.md"
    source.parent.mkdir()
    source.write_text("![Caption](../../output/figures/example.png)\n", encoding="utf-8")
    hydrated = tmp_path / "output" / "manuscript" / source.name
    hydrated.parent.mkdir()
    shutil.copyfile(source, hydrated)

    command = [sys.executable, str(script)]
    checked = subprocess.run(command, check=False, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr

    figure.unlink()
    broken = subprocess.run(command, check=False, capture_output=True, text=True)
    assert broken.returncode == 1
    assert "docs/manuscript/chapter.md: broken link" in broken.stderr
    assert "output/manuscript/" not in broken.stderr
