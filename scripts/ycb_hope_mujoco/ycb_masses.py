"""Official YCB masses (kg) for the standard YCB-Video object subset."""

from __future__ import annotations

import re
from typing import Final

# Values are in kilograms and correspond to the standard YCB-Video 21-object set.
OFFICIAL_YCB_MASSES_KG: Final[dict[str, float]] = {
    "002_master_chef_can": 0.414,
    "003_cracker_box": 0.411,
    "004_sugar_box": 0.514,
    "005_tomato_soup_can": 0.349,
    "006_mustard_bottle": 0.603,
    "007_tuna_fish_can": 0.171,
    "008_pudding_box": 0.187,
    "009_gelatin_box": 0.097,
    "010_potted_meat_can": 0.370,
    "011_banana": 0.066,
    "019_pitcher_base": 0.178,
    "021_bleach_cleanser": 1.131,
    "024_bowl": 0.147,
    "025_mug": 0.118,
    "035_power_drill": 0.895,
    "036_wood_block": 0.729,
    "037_scissors": 0.082,
    "040_large_marker": 0.0158,
    "051_large_clamp": 0.125,
    "052_extra_large_clamp": 0.202,
    "061_foam_brick": 0.028,
}

DEFAULT_YCB_OBJECTS: Final[tuple[str, ...]] = tuple(sorted(OFFICIAL_YCB_MASSES_KG))


def _normalize_name(name: str) -> str:
    normalized = name.strip().lower()
    normalized = normalized.replace("-", "_").replace(" ", "_")
    normalized = re.sub(r"[^a-z0-9_]", "", normalized)
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")


def canonicalize_ycb_name(name: str) -> str:
    """Canonicalize a YCB object name to the common `<id>_<label>` format."""
    token = _normalize_name(name)
    if token in OFFICIAL_YCB_MASSES_KG:
        return token

    suffix_aliases = {
        canonical.split("_", maxsplit=1)[1]: canonical
        for canonical in OFFICIAL_YCB_MASSES_KG
    }
    if token in suffix_aliases:
        return suffix_aliases[token]

    friendly_aliases = {
        "mustard_bottle": "006_mustard_bottle",
        "potted_meat": "010_potted_meat_can",
        "potted_meat_can": "010_potted_meat_can",
        "master_chef": "002_master_chef_can",
        "master_chef_can": "002_master_chef_can",
        "tomato_soup": "005_tomato_soup_can",
        "tomato_soup_can": "005_tomato_soup_can",
    }
    return friendly_aliases.get(token, token)


def lookup_ycb_mass_kg(name: str) -> float | None:
    """Return mass in kilograms for a YCB object, when available."""
    return OFFICIAL_YCB_MASSES_KG.get(canonicalize_ycb_name(name))
