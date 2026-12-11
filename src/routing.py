"""Business layer: turn model outputs into a routing decision. Plain rules, no ML."""
from __future__ import annotations

from .data import ASPECTS

TEAM_OF_ASPECT = {
    "SER&ACC": "CS/Logistics",
    "BATTERY": "Tech support",
    "PERFORMANCE": "Tech support",
    "SCREEN": "Tech support",
    "CAMERA": "Tech support",
    "STORAGE": "Tech support",
    "FEATURES": "Tech support",
    "PRICE": "Sales",
    "DESIGN": "Product feedback",
    "GENERAL": "Product feedback",
}
DEFAULT_TEAM = "General inbox"
assert set(TEAM_OF_ASPECT) == set(ASPECTS)


def route_from_vector(vec) -> dict:
    """vec: 11 binary values in data.LABELS order (10 aspects + NEG)."""
    aspects = [a for a, v in zip(ASPECTS, vec[: len(ASPECTS)]) if v]
    teams = sorted({TEAM_OF_ASPECT[a] for a in aspects}) or [DEFAULT_TEAM]
    return {
        "aspects": aspects,
        "teams": teams,
        "priority": "High" if vec[len(ASPECTS)] else "Normal",
    }
