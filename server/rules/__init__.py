"""Pluggable character rule packs & localized entity names for SpireAdvisor explainer."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import defect_policy

log = logging.getLogger("advisor_rules")
_RULES_DIR = Path(__file__).resolve().parent

_NAMES_CACHE: dict[str, dict[str, list[str]]] | None = None
_PACK_CACHE: dict[str, "CharacterRulePack | None"] = {}


@dataclass(frozen=True)
class CharacterRulePack:
    character: str
    policy: Any
    tiers: dict[str, Any]

    def grade(self, domain: str, act_index: int, entity_name: str | None) -> str | None:
        if not entity_name:
            return None
        by_domain = self.tiers.get("grades", {}).get(domain, {})
        by_act = by_domain.get(str(act_index))
        if not by_act:
            # Fallback to clamped act index if act_index > 2 (e.g. Act 4 / special)
            by_act = by_domain.get(str(min(2, max(0, act_index))), {})
        return by_act.get(entity_name)


def _load_names() -> dict[str, dict[str, list[str]]]:
    global _NAMES_CACHE
    if _NAMES_CACHE is None:
        p = _RULES_DIR / "names.json"
        if p.is_file():
            try:
                _NAMES_CACHE = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning("failed to load %s: %s", p, e)
                _NAMES_CACHE = {}
        else:
            _NAMES_CACHE = {}
    return _NAMES_CACHE


def display_name(category: str, key: str | None, lang: str = "zh") -> str:
    """Return official localized name for a card / relic / potion / encounter id."""
    if not key:
        return ""
    table = _load_names().get(category, {})
    pair = table.get(key)
    if pair and len(pair) >= 2:
        return pair[0] if lang == "zh" else pair[1]
    return key.replace("_", " ").title()


def load_character_pack(character: str | None) -> CharacterRulePack | None:
    """Load the distilled rule pack for ``character`` if available, else None."""
    if not character:
        return None
    ch = character.strip().upper()
    if ch in _PACK_CACHE:
        return _PACK_CACHE[ch]
    if ch == "DEFECT":
        p = _RULES_DIR / "defect_tiers.json"
        if p.is_file():
            try:
                tiers = json.loads(p.read_text(encoding="utf-8"))
                pack = CharacterRulePack(character="DEFECT", policy=defect_policy, tiers=tiers)
                _PACK_CACHE[ch] = pack
                return pack
            except Exception as e:
                log.warning("failed to load defect_tiers.json: %s", e)
    _PACK_CACHE[ch] = None
    return None
