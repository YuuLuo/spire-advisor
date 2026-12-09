"""Pluggable character rule packs & localized entity names for SpireAdvisor explainer."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import character_policies, defect_policy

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

    def beta(self, domain: str, act_index: int, entity_name: str | None) -> float | None:
        if not entity_name:
            return None
        by_domain = self.tiers.get(domain, {}).get("beta", {})
        by_act = by_domain.get(str(act_index))
        if not by_act:
            by_act = by_domain.get(str(min(2, max(0, act_index))), {})
        val = by_act.get(entity_name)
        return float(val) if val is not None else None

    def top_percentile(self, domain: str, act_index: int, entity_name: str | None) -> int | None:
        """Return 1..100 top-percentile rank (smaller = stronger, e.g. 8 means top 8%) in this act."""
        if not entity_name:
            return None
        by_domain = self.tiers.get(domain, {}).get("beta", {})
        act_key = str(act_index) if str(act_index) in by_domain else str(min(2, max(0, act_index)))
        by_act = by_domain.get(act_key)
        if not by_act or entity_name not in by_act:
            return None
        target = float(by_act[entity_name])
        total = len(by_act)
        if total <= 0:
            return None
        better = sum(1 for v in by_act.values() if float(v) > target)
        pct = int(round(100.0 * (better + 1) / total))
        return max(1, min(100, pct))

    def card_lifecycle(self, card_name: str | None, act_index: int, lang: str = "zh") -> tuple[str, str, str]:
        """Translate 3-act card strength trajectory into plain-language player cues.

        Returns ``(hud_phrase, short_tag, detail_phrase)`` without abstract S/A/B/C/D jargon.
        """
        zh = lang == "zh"
        if not card_name:
            return ("", "", "")
        rank_map = {"S": 4, "A": 3, "B": 2, "C": 1, "D": 0}
        clamped = min(2, max(0, int(act_index)))
        act_num = clamped + 1
        g = [self.grade("card_reward", a, card_name) for a in (0, 1, 2)]
        b = [self.beta("card_reward", a, card_name) for a in (0, 1, 2)]
        cur_g = g[clamped]
        if cur_g is None:
            return ("", "", "")
        r = [rank_map[x] if x in rank_map else None for x in g]
        cur_r = r[clamped]
        assert cur_r is not None
        pct = self.top_percentile("card_reward", clamped, card_name)
        pct_zh = f"本幕抓牌前{pct}%" if pct is not None and pct <= 50 else (f"本幕抓牌后{100 - pct}%" if pct is not None else "")
        pct_en = f"top {pct}% this act" if pct is not None and pct <= 50 else (f"bottom {100 - pct}% this act" if pct is not None else "")

        r0, r1, r2 = r
        b0, b2 = b[0], b[2]

        # 1. Strong across all 3 acts
        if r0 is not None and r1 is not None and r2 is not None and r0 >= 3 and r1 >= 3 and r2 >= 3:
            if cur_r == 4 and (pct is None or pct <= 15):
                return (
                    ("全期核心（三幕皆顶尖）", "全期核心", f"第1→3幕均排最顶尖（{pct_zh}）")
                    if zh
                    else ("All-act core", "All-act core", f"Top priority across all 3 acts ({pct_en})")
                )
            return (
                ("全期强卡（三幕都好用）", "全期强卡", f"第1→3幕一直好用（{pct_zh}）")
                if zh
                else ("Strong all run", "Strong all run", f"Consistently strong Acts 1–3 ({pct_en})")
            )

        # 2. Early carry that falls off by Act 3
        falls_off = (
            r0 is not None
            and r2 is not None
            and ((r0 >= 3 and r2 <= 1) or (r0 >= 2 and r2 <= 1 and b0 is not None and b2 is not None and (b0 - b2) >= 2.5))
        )
        if falls_off:
            if clamped == 0:
                return (
                    ("前期强势（第3幕走弱）", "前期强势", f"第1幕抢节奏很强（{pct_zh}），但第3幕身价会明显下跌")
                    if zh
                    else ("Strong early (falls off Act 3)", "Early carry", f"Great Act 1 tempo ({pct_en}), falls off in Act 3")
                )
            if clamped == 1:
                if cur_r >= 3:
                    return (
                        ("前中期强卡（第3幕走弱）", "前中期强", f"第1–2幕依然好用（{pct_zh}），到第3幕开始乏力")
                        if zh
                        else ("Strong early-mid (fades Act 3)", "Early-mid", f"Still strong in Act 2 ({pct_en}), fades in Act 3")
                    )
                return (
                    ("前期过渡卡（中后期转弱）", "前期过渡", "主要靠第1幕发力，第2幕起已逐渐走弱")
                    if zh
                    else ("Act 1 tempo card (fading)", "Fading early", "Mainly an Act 1 bridge card; weaker from Act 2 onward")
                )
            return (
                ("前期卡（第3幕已明显走弱）", "后期走弱", "这张牌主要用来过前期，第3幕抓牌价值已大幅下降")
                if zh
                else ("Early-only card (weak in Act 3)", "Weak late", "Mainly an early-game card; value drops sharply in Act 3")
            )

        # 3. Late-game scaler (starts slow, surges in Act 2-3)
        scales_late = r0 is not None and r2 is not None and ((r0 <= 1 and r2 >= 3) or (r0 == 2 and r2 == 4))
        if scales_late:
            if clamped == 0:
                if cur_r <= 1:
                    return (
                        ("后期成长卡（第1幕偏慢，第3幕发力）", "后期成长", "第1幕容易卡节奏，但到第3幕身价大幅上涨")
                        if zh
                        else ("Late scaler (slow in Act 1)", "Late scaler", "Slow in Act 1, scales into a top Act 3 pick")
                    )
                return (
                    ("越往后越强（中后期成核心）", "后期核心", f"第1幕可用（{pct_zh}），第2–3幕会涨成核心强卡")
                    if zh
                    else ("Scales into late core", "Scales late", f"Solid now ({pct_en}) and becomes core in Acts 2–3")
                )
            return (
                ("中后期发力核心（越往后越强）", "中后期核心", f"现阶段已进入强势期（{pct_zh}），越往后越强")
                if zh
                else ("Mid-late powerhouse", "Late core", f"Now in its power spike ({pct_en}) and keeps scaling")
            )

        # 4. Act 1 solid, fades to average (B)
        if r0 is not None and r2 is not None and r0 >= 3 and r2 == 2:
            if clamped == 0:
                return (
                    ("第1幕好用（中后期偏平庸）", "前期好用", f"第1幕表现扎实（{pct_zh}），中后期只是普通过渡卡")
                    if zh
                    else ("Good Act 1 (average later)", "Good early", f"Reliable in Act 1 ({pct_en}), average later")
                )
            return (
                ("本幕中规中矩（前期更亮眼）", "本幕可用", "第1幕表现更好，当前幕属于普通过渡卡")
                if zh
                else ("Average now (better early)", "Average", "Stronger in Act 1; modest bridge pick now")
            )

        # 5. Weak across the board in this archetype
        if r0 is not None and r1 is not None and r2 is not None and r0 <= 1 and r1 <= 1 and r2 <= 1:
            if cur_r == 0:
                return (
                    ("常规球系打法很少拿", "常规少拿", f"在 91% 胜率球系思路下全期偏弱（{pct_zh}）")
                    if zh
                    else ("Rarely picked in orb builds", "Low priority", f"Weak across all acts in the orb-focused build ({pct_en})")
                )
            return (
                ("常规打法性价比一般", "性价比一般", f"在当前主流构筑下收益一般（{pct_zh}）")
                if zh
                else ("Below bar in standard builds", "Below bar", f"Modest value in standard builds ({pct_en})")
            )

        # 6. Fallback by current act strength
        if cur_r == 4:
            return (
                ("本幕顶尖核心", "本幕核心", f"第{act_num}幕抓牌优先级顶尖（{pct_zh}）")
                if zh
                else (f"Act {act_num} top core", "Act core", f"Top-tier Act {act_num} pick ({pct_en})")
            )
        if cur_r == 3:
            return (
                ("本幕高优先级好卡", "本幕好卡", f"第{act_num}幕表现扎实（{pct_zh}）")
                if zh
                else (f"Strong Act {act_num} pick", "Strong pick", f"Strong Act {act_num} card ({pct_en})")
            )
        if cur_r == 2:
            return (
                ("本幕可用过渡牌", "本幕可用", f"第{act_num}幕属于中规中矩的可用牌（{pct_zh}）")
                if zh
                else (f"Playable Act {act_num} card", "Playable", f"Mid-tier Act {act_num} pick ({pct_en})")
            )
        if cur_r == 1:
            return (
                ("本幕性价比偏低", "本幕偏弱", f"第{act_num}幕抓牌价值偏低（{pct_zh}）")
                if zh
                else (f"Weak Act {act_num} pick", "Weak pick", f"Low Act {act_num} priority ({pct_en})")
            )
        return (
            ("本幕很少抓", "本幕少抓", f"第{act_num}幕抓牌优先级垫底（{pct_zh}）")
            if zh
            else (f"Rarely picked Act {act_num}", "Skip-tier", f"Bottom Act {act_num} priority ({pct_en})")
        )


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
    policy = character_policies.POLICIES.get(ch)
    if policy is not None:
        p = _RULES_DIR / f"{ch.lower()}_tiers.json"
        if p.is_file():
            try:
                tiers = json.loads(p.read_text(encoding="utf-8"))
                pack = CharacterRulePack(character=ch, policy=policy, tiers=tiers)
                _PACK_CACHE[ch] = pack
                return pack
            except Exception as e:
                log.warning("failed to load %s: %s", p.name, e)
    _PACK_CACHE[ch] = None
    return None
