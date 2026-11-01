"""Fetch the models the project uses, at pinned versions. None of them are committed.

    python scripts/fetch_assets.py                   # Franka Panda (MuJoCo, ~34 MB)
    python scripts/fetch_assets.py --from-clone DIR  # ...copied from an existing menagerie checkout
    python scripts/fetch_assets.py --models          # + voice models: Qwen3-ASR-0.6B (~1.9 GB) and
                                                     #   Kokoro-82M (~0.4 GB) into assets/models/

All are Apache-2.0. Weights live outside git (GitHub rejects files over 100 MB); this script
makes every checkout reproducible instead. The code looks in assets/ first.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "b0655057a9df2abe39ea7fc989914ba6f248301c"
MODEL = "franka_emika_panda"
KEEP = ("panda.xml", "LICENSE", "README.md")
DEST = Path(__file__).resolve().parent.parent / "assets" / MODEL
MODELS_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"

# Hugging Face repo -> (pinned revision, files to fetch; None = everything)
VOICE_MODELS: dict[str, tuple[str, list[str] | None]] = {
    "Qwen/Qwen3-ASR-0.6B": ("5eb144179a02acc5e5ba31e748d22b0cf3e303b0", None),
    "hexgrad/Kokoro-82M": (
        "f3ff3571791e39611d31c381e3a41a3af07b4987",
        ["config.json", "kokoro-v1_0.pth", "voices/*.pt", "LICENSE*", "README.md"],
    ),
}


def fetch_voice_models() -> None:
    from huggingface_hub import snapshot_download

    for repo, (revision, patterns) in VOICE_MODELS.items():
        dest = MODELS_DIR / repo.split("/")[1]
        print(f"fetching {repo}@{revision[:8]} into {dest} ...", flush=True)
        snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=patterns)
    print(f"voice models installed into {MODELS_DIR}")


def _copy(src: Path) -> None:
    if not (src / "panda.xml").is_file():
        sys.exit(f"{src} does not look like the {MODEL} folder (no panda.xml)")
    DEST.mkdir(parents=True, exist_ok=True)
    for name in KEEP:
        shutil.copy2(src / name, DEST / name)
    shutil.copytree(src / "assets", DEST / "assets", dirs_exist_ok=True)
    print(f"installed {MODEL} into {DEST}")


def _clone(workdir: Path) -> Path:
    clone = workdir / "menagerie"
    subprocess.run(
        ["git", "clone", "-q", "--filter=blob:none", "--sparse", "--no-checkout", REPO, str(clone)],
        check=True,
    )
    subprocess.run(["git", "sparse-checkout", "set", MODEL], check=True, cwd=clone)
    subprocess.run(["git", "checkout", "-q", COMMIT], check=True, cwd=clone)
    return clone / MODEL


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--from-clone", type=Path, help="existing mujoco_menagerie checkout to copy from")
    parser.add_argument("--models", action="store_true", help="also fetch the speech and voice models")
    parser.add_argument("--only-models", action="store_true", help="fetch only the speech and voice models")
    ns = parser.parse_args()
    if not ns.only_models:
        if ns.from_clone:
            _copy(ns.from_clone / MODEL)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                _copy(_clone(Path(tmp)))
    if ns.models or ns.only_models:
        fetch_voice_models()


if __name__ == "__main__":
    main()
