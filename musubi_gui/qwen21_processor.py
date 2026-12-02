"""Share the Qwen3-VL processor the pinned Qwen-Image 2.1 code loads by repository name, so Runs need no Hub access."""

import json
import os
import shutil
from pathlib import Path

from musubi_gui.snapshots import digest_file

REPOSITORY = "models--Qwen--Qwen-Image-2.1"
COMMIT = "d26bb61231c349cf6b7896fa83353113880e1ba3"  # pragma: allowlist secret
SUBFOLDER = "processor"
# An empty file with this name in the shared copy returns every Run to downloading with Hub access on.
DISABLED = "disabled"
# The processor folder of Qwen/Qwen-Image-2.1 at COMMIT. A different download stays in its own Run.
FILES = {
    "added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",  # pragma: allowlist secret
    "chat_template.jinja": "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",  # pragma: allowlist secret
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",  # pragma: allowlist secret
    "preprocessor_config.json": "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",  # pragma: allowlist secret
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",  # pragma: allowlist secret
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",  # pragma: allowlist secret
    "tokenizer_config.json": "81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5",  # pragma: allowlist secret
    "video_preprocessor_config.json": "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1",  # pragma: allowlist secret
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",  # pragma: allowlist secret
}


def shared_directory(cache_root: str) -> Path:
    return Path(cache_root) / "shared" / "qwen-image-21-processor"


def verified(folder: Path) -> bool:
    try:
        return all(digest_file(folder / name) == expected for name, expected in FILES.items())
    except OSError:
        return False


def _snapshot(run_cache: Path) -> Path:
    return run_cache / "huggingface" / "hub" / REPOSITORY / "snapshots" / COMMIT / SUBFOLDER


def publish(source: Path, shared: Path) -> bool:
    """Keep a verified processor folder, from a Run's download or the model download, for later Runs."""
    if not verified(source):
        return False
    if verified(shared):
        return True
    shared.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        pending = shared / f".pending-{name}"
        shutil.copyfile(source / name, pending)
        os.replace(pending, shared / name)
    return verified(shared)


def publish_shared(run_cache: Path, shared: Path) -> bool:
    return publish(_snapshot(run_cache), shared)


def model_processor(text_encoder: str) -> Path | None:
    """The processor folder beside a text encoder folder from a download of the whole repository."""
    return Path(text_encoder).parent / SUBFOLDER if text_encoder else None


def seed_run(shared: Path, run_cache: Path, model: Path | None = None) -> bool:
    """Lay out the shared copy as a Hub cache entry; False leaves the Run to download it as before."""
    if (shared / DISABLED).exists():
        return False
    if not verified(shared) and not (model and publish(model, shared)):
        return False
    folder = _snapshot(run_cache)
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(shared / name, folder / name)
    # As for the Wan tokenizer: online, the missing config gives an empty one; offline, transformers
    # treats it as a connection error even with a .no_exist marker.
    (folder / "config.json").write_text(json.dumps({}), encoding="utf-8")
    refs = run_cache / "huggingface" / "hub" / REPOSITORY / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(COMMIT, encoding="utf-8")
    return True
