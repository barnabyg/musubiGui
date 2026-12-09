"""The model families a Job can train, and the facts every module needs about each one."""

from pathlib import Path
from typing import Literal, get_args

Family = Literal["wan", "h3", "qwen21", "flux2"]
FAMILIES: tuple[Family, ...] = get_args(Family)

# Settings model keys each family's recipe reads; a Job may override only these.
COMPONENTS: dict[Family, tuple[str, ...]] = {
    "wan": ("wan_low", "wan_high", "wan_vae", "wan_t5"),
    "h3": ("h3_dit", "h3_video_vae", "h3_audio_vae", "h3_text"),
    "flux2": ("flux2_dit", "flux2_vae", "flux2_text"),
    "qwen21": ("qwen21_dit", "qwen21_vae", "qwen21_text"),
}

# Width and height step of each pinned recipe's buckets and samples.
GEOMETRY_MULTIPLE: dict[Family, int] = {"wan": 16, "h3": 32, "qwen21": 32, "flux2": 16}

# Families whose pinned recipe trains on still images only.
IMAGE_ONLY: frozenset[Family] = frozenset({"qwen21", "flux2"})

IMAGE_RECIPE = "text-to-image"

# How messages name each family's pinned recipe.
RECIPE_NAMES: dict[Family, str] = {"wan": "WAN", "h3": "H3", "qwen21": "Qwen-Image 2.1", "flux2": "FLUX.2 [dev]"}

# Components that upstream also reads from a Diffusers or Transformers folder.
FOLDER_COMPONENTS: frozenset[str] = frozenset(COMPONENTS["qwen21"])


def component_present(name: str, value: str) -> bool:
    path = Path(value)
    return path.is_file() or (name in FOLDER_COMPONENTS and path.is_dir())
