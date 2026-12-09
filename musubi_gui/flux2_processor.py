"""Copy only the qualified Mistral processor into each isolated Run cache."""

import hashlib
import os
import shutil
from pathlib import Path

REPOSITORY = "models--mistralai--Mistral-Small-3.1-24B-Instruct-2503"
REVISION = "6422280d08bb8453a133c022ef110d6fdef41559"  # pragma: allowlist secret
FILES = {
    "chat_template.jinja": "cf12be1037dcb97b730227f70fb7a996c9b0ea5a153ae8d1b35472a8f2ef8fbd",  # pragma: allowlist secret
    "config.json": "ce3ec410cac74da358f786c574b73b6624c50c8bb876bcb628f06500fe07adcc",  # pragma: allowlist secret
    "preprocessor_config.json": "0f1a312ed75c86bccdf65333b5b43507f597028d895dbb9cf9f16be9f87b52f1",  # pragma: allowlist secret
    "tokenizer.json": "b76085f9923309d873994d444989f7eb6ec074b06f25b58f1e8d7b7741070949",  # pragma: allowlist secret
    "tokenizer_config.json": "ecb7e794c04fa31aa6d8e0756457f5dc084b5443a30fad0d5abfb0ad770d8e91",  # pragma: allowlist secret
}
MISSING = (
    "FLUX.2 dev needs the Mistral processor in the local Hugging Face cache. "
    "Run hf download mistralai/Mistral-Small-3.1-24B-Instruct-2503 " + " ".join(FILES) + " --revision " + REVISION
)


def source() -> Path:
    default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    home = Path(os.environ.get("HF_HOME", default))
    hub = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or home / "hub")
    return hub.expanduser() / REPOSITORY / "snapshots" / REVISION


def verified(folder: Path) -> bool:
    try:
        return all(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest for name, digest in FILES.items())
    except OSError:
        return False


def available() -> bool:
    return verified(source())


def seed_run(cache: Path) -> None:
    repo = cache / "huggingface" / "hub" / REPOSITORY
    target = repo / "snapshots" / REVISION
    if not verified(target):
        if not available():
            raise ValueError(MISSING)
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copyfile(source() / name, target / name)
        if not verified(target):
            raise ValueError(MISSING)
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs/main").write_text(REVISION, encoding="utf-8")
