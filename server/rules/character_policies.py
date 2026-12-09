"""Locked Standard A10 out-of-combat programmatic policies (PPL-TSC) for all 5 additional characters.

Exact numeric parity with experiments/ooc-rules/<char>/rules_<char>.py + policy_core.py,
extended to return per-term additive attribution for real-time SpireAdvisor explanations.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from . import defect_policy

TermFn = Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], float]

# ---------------------------------------------------------------------------
# Shared map & relic helpers (exact parity with defect_policy & policy_core)
# ---------------------------------------------------------------------------
health = defect_policy.health
route = defect_policy.route
count_group = defect_policy.count_group
pick = defect_policy.pick
entity_key = defect_policy.entity_key
default_offset = defect_policy.default_offset

RECOVERY_GIFTS = defect_policy.RECOVERY_GIFTS
TEMPO_GIFTS = defect_policy.TEMPO_GIFTS

_BASE_DEFENSIVE_RELICS = frozenset({"LIZARD_TAIL", "ORICHALCUM", "ANCHOR", "FAKE_ANCHOR", "GORGET", "PANTOGRAPH"})


def _make_elite(default_line: float) -> TermFn:
    def elite(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        line = float(thresholds.get("elite_health", default_line))
        return float(action.get("point_type") == "Elite") * (health(obs) - line + 0.07 * min(2, int(obs.get("potion_count", 0))))
    return elite


def _make_costly_curve(energy_set: frozenset[str], base_density: float) -> TermFn:
    def costly_curve(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        density = max(0.0, int(obs.get("cost2plus_count", 0)) / max(1, int(obs["deck_size"])) - base_density)
        if action.get("card_name") in energy_set:
            return density * 5.0
        return -density * 5.0 if pick(action) and int(action.get("energy_cost", 0)) >= 2 else 0.0
    return costly_curve


def _make_damage_gap(tempo_set: frozenset[str]) -> TermFn:
    def damage_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        cond = action.get("card_name") in tempo_set and obs["act_index"] == 0
        return float(cond) * max(0.0, 1.0 - count_group(obs, tempo_set) / 4.0)
    return damage_gap


def _make_draw_gap(draw_set: frozenset[str], mult: float = 5.0) -> TermFn:
    def draw_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        draw = action.get("card_name") in draw_set or bool((action.get("catalog_flags") or {}).get("has_draw_var"))
        return float(draw) * max(0.0, 1.0 - count_group(obs, draw_set) * mult / max(1, int(obs["deck_size"])))
    return draw_gap


def _make_early_skip(deck_floor: int) -> TermFn:
    def early_skip(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        if obs["act_index"] != 0 or obs["act_floor"] < 4 or action.get("alt") != "SKIP":
            return 0.0
        return min(1.0, max(0.0, (int(obs["deck_size"]) - deck_floor) / 5.0))
    return early_skip


def _make_shop_defense(def_set: frozenset[str]) -> TermFn:
    def shop_defense(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        cond = action.get("kind") == "shop_relic" and action.get("relic_name") in def_set
        return float(cond) * (1.0 - health(obs))
    return shop_defense


def _make_shop_synergy(class_relics: frozenset[str]) -> TermFn:
    def shop_synergy(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        return float(action.get("kind") == "shop_relic" and action.get("relic_name") in class_relics)
    return shop_synergy


def _make_synergy(name: str, targets: frozenset[str], makers: frozenset[str], denom: float) -> TermFn:
    def _fn(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        return float(action.get("card_name") in targets) * min(1.0, count_group(obs, makers) / denom)
    _fn.__name__ = name
    return _fn


def _make_gap(name: str, group: frozenset[str], denom: float) -> TermFn:
    def _fn(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
        return float(action.get("card_name") in group) * max(0.0, 1.0 - count_group(obs, group) / denom)
    _fn.__name__ = name
    return _fn


class AdditiveCharacterPolicy:
    """Character-specific additive PPL-TSC evaluator with exact per-term attribution."""

    def __init__(
        self,
        character: str,
        terms: dict[str, tuple[tuple[TermFn, float], ...]],
        groups: dict[str, frozenset[str]],
        early_skip_line: int = 11,
    ) -> None:
        self.character = character
        self.TERMS = terms
        self.groups = groups
        self.early_skip_line = early_skip_line

    def evaluate(self, domain: str, obs: Mapping[str, Any], tiers: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
        config = tiers.get(domain, {})
        weights = config.get("weights", {})
        thresholds = config.get("thresholds", {})
        act_str = str(obs["act_index"])
        act_table = config.get("beta", {}).get(act_str, {})
        eligible = set(obs.get("override_eligible_indices", ()))
        out: dict[int, dict[str, Any]] = {}
        for action in obs.get("candidates", ()):
            idx = int(action["action_idx"])
            if idx not in eligible:
                continue
            key = entity_key(domain, obs, action)
            offset = default_offset(domain, obs, action, config.get("shop_offsets"))
            beta = float(act_table.get(key, 0.0)) if key else 0.0
            contribs: dict[str, float] = {}
            total = offset + beta
            for fn, initial in self.TERMS[domain]:
                name = fn.__name__
                w = float(weights.get(name, initial))
                val = w * float(fn(obs, action, thresholds, tiers))
                contribs[name] = val
                total += val
            if not math.isfinite(total):
                total = 0.0
            out[idx] = {
                "total": total,
                "offset": offset,
                "beta": beta,
                "entity_key": key,
                "contribs": contribs,
                "candidate": action,
            }
        return out


def _std_map_terms(elite_default: float) -> tuple[tuple[TermFn, float], ...]:
    return (
        (_make_elite(elite_default), 3.0),
        (defect_policy.rest_distance, 1.0),
        (defect_policy.early_fight, 0.5),
        (defect_policy.unknown_room, 0.5),
        (defect_policy.funded_shop, 0.5),
        (defect_policy.route_elites, 0.7),
        (defect_policy.route_rests, 0.4),
        (defect_policy.elite_safety, 1.5),
        (defect_policy.boss_pressure, 0.25),
    )


def _std_relic_terms(def_relics: frozenset[str], class_relics: frozenset[str]) -> tuple[tuple[TermFn, float], ...]:
    return (
        (defect_policy.shop_price, 0.8),
        (defect_policy.shop_removal, 1.0),
        (defect_policy.shop_potion, 0.5),
        (defect_policy.shop_card_bargain, 1.0),
        (_make_shop_defense(def_relics), 0.5),
        (_make_shop_synergy(class_relics), 0.5),
        (defect_policy.ancient_health, 0.5),
        (defect_policy.ancient_tempo, 0.5),
    )


# ---------------------------------------------------------------------------
# 1. SILENT
# ---------------------------------------------------------------------------
SILENT_GROUPS: dict[str, frozenset[str]] = {
    "POISON_MAKERS": frozenset({"DEADLY_POISON", "POISONED_STAB", "BOUNCING_FLASK", "NOXIOUS_FUMES", "HAZE", "SNAKEBITE", "CORROSIVE_WAVE", "ENVENOM", "OUTBREAK"}),
    "POISON_PAYOFF": frozenset({"ACCELERANT", "BUBBLE_BUBBLE", "MIRAGE", "OUTBREAK", "NOXIOUS_FUMES"}),
    "SHIV_MAKERS": frozenset({"BLADE_DANCE", "CLOAK_AND_DAGGER", "LEADING_STRIKE", "INFINITE_BLADES", "HIDDEN_DAGGERS", "UP_MY_SLEEVE", "BLADE_OF_INK", "STORM_OF_STEEL", "FAN_OF_KNIVES"}),
    "SHIV_PAYOFF": frozenset({"ACCURACY", "FAN_OF_KNIVES", "PHANTOM_BLADES", "KNIFE_TRAP", "FINISHER", "AFTERIMAGE", "ENVENOM"}),
    "DISCARD_MAKERS": frozenset({"ACROBATICS", "PREPARED", "DAGGER_THROW", "CALCULATED_GAMBLE", "SURVIVOR", "TOOLS_OF_THE_TRADE", "HIDDEN_DAGGERS", "STORM_OF_STEEL", "SHADOW_STEP"}),
    "SLY_DISCARD_PAYOFF": frozenset({"REFLEX", "TACTICIAN", "RICOCHET", "FLICK_FLACK", "MEMENTO_MORI", "UNTOUCHABLE", "ABRASIVE"}),
    "EARLY_TEMPO": frozenset({"BACKSTAB", "DASH", "PREDATOR", "DAGGER_SPRAY", "DAGGER_THROW", "POISONED_STAB", "LEADING_STRIKE", "BLADE_DANCE", "SUCKER_PUNCH", "SLICE", "ECHOING_SLASH"}),
    "ENERGY": frozenset({"ADRENALINE", "TACTICIAN", "SIDESTEP", "BULLET_TIME", "OUTMANEUVER"}),
    "DRAW": frozenset({"ACROBATICS", "BACKFLIP", "ADRENALINE", "EXPERTISE", "PREPARED", "ESCAPE_PLAN", "CALCULATED_GAMBLE", "REFLEX"}),
    "DEFENSIVE_RELICS": _BASE_DEFENSIVE_RELICS | frozenset({"PAPER_KRANE", "TOUGH_BANDAGES"}),
    "CLASS_RELICS": frozenset({"PAPER_KRANE", "TOUGH_BANDAGES", "TINGSHA", "SNECKO_SKULL", "TWISTED_FUNNEL", "HELICAL_DART", "NINJA_SCROLL", "KUNAI", "SHURIKEN", "ORNAMENTAL_FAN"}),
}
SILENT_POLICY = AdditiveCharacterPolicy(
    "SILENT",
    terms={
        "map": _std_map_terms(0.62),
        "relic": _std_relic_terms(SILENT_GROUPS["DEFENSIVE_RELICS"], SILENT_GROUPS["CLASS_RELICS"]),
        "card_reward": (
            (defect_policy.skip_thick, 1.0),
            (defect_policy.duplicates, 1.0),
            (defect_policy.upgraded, 1.0),
            (_make_costly_curve(SILENT_GROUPS["ENERGY"], 0.15), 0.7),
            (_make_damage_gap(SILENT_GROUPS["EARLY_TEMPO"]), 1.0),
            (defect_policy.block_gap, 0.6),
            (_make_draw_gap(SILENT_GROUPS["DRAW"], 4.0), 0.8),
            (_make_synergy("poison_engine", SILENT_GROUPS["POISON_PAYOFF"], SILENT_GROUPS["POISON_MAKERS"], 3.0), 0.8),
            (_make_synergy("shiv_engine", SILENT_GROUPS["SHIV_PAYOFF"], SILENT_GROUPS["SHIV_MAKERS"], 3.0), 0.8),
            (_make_synergy("discard_sly_engine", SILENT_GROUPS["SLY_DISCARD_PAYOFF"], SILENT_GROUPS["DISCARD_MAKERS"], 4.0), 0.8),
            (_make_synergy("discard_enabler_synergy", SILENT_GROUPS["DISCARD_MAKERS"], SILENT_GROUPS["SLY_DISCARD_PAYOFF"], 3.0), 0.6),
            (_make_early_skip(13), 0.7),
        ),
    },
    groups=SILENT_GROUPS,
    early_skip_line=13,
)

# ---------------------------------------------------------------------------
# 2. IRONCLAD
# ---------------------------------------------------------------------------
IRONCLAD_GROUPS: dict[str, frozenset[str]] = {
    "EXHAUST_ENABLERS": frozenset({"TRUE_GRIT", "BURNING_PACT", "SECOND_WIND", "CORRUPTION", "FIEND_FIRE", "CINDER", "HAVOC", "BRAND", "STOKE", "THRASH", "OFFERING", "IMPERVIOUS"}),
    "EXHAUST_PAYOFF": frozenset({"DARK_EMBRACE", "FEEL_NO_PAIN", "ASHEN_STRIKE", "EVIL_EYE", "FORGOTTEN_RITUAL", "MIDNIGHT", "PACTS_END", "HOWL_FROM_BEYOND", "DRUM_OF_BATTLE"}),
    "STRENGTH_MAKERS": frozenset({"INFLAME", "DEMON_FORM", "BRAND", "RUPTURE", "DOMINATE", "FIGHT_ME", "SETUP_STRIKE"}),
    "STRENGTH_PAYOFF": frozenset({"SWORD_BOOMERANG", "TWIN_STRIKE", "WHIRLWIND", "CONFLAGRATION", "DISMANTLE", "FIEND_FIRE", "THRASH", "TEAR_ASUNDER", "ANGER"}),
    "VULN_MAKERS": frozenset({"BASH", "BREAK", "TAUNT", "THUNDERCLAP", "TREMBLE", "UPPERCUT", "MOLTEN_FIST", "DOMINATE"}),
    "VULN_PAYOFF": frozenset({"BULLY", "CRUELTY", "COLOSSUS", "DISMANTLE", "VICIOUS", "MOLTEN_FIST"}),
    "SELF_HP_MAKERS": frozenset({"BLOODLETTING", "BLOOD_WALL", "BRAND", "BREAKTHROUGH", "CRIMSON_MANTLE", "HEMOKINESIS", "INFERNO", "OFFERING"}),
    "SELF_HP_PAYOFF": frozenset({"RUPTURE", "INFERNO", "SPITE", "TEAR_ASUNDER"}),
    "BLOCK_MAKERS": frozenset({"STONE_ARMOR", "CRIMSON_MANTLE", "SHRUG_IT_OFF", "FLAME_BARRIER", "IMPERVIOUS", "FEEL_NO_PAIN", "SECOND_WIND", "TRUE_GRIT", "COLOSSUS"}),
    "BLOCK_PAYOFF": frozenset({"BARRICADE", "BODY_SLAM", "JUGGERNAUT", "UNMOVABLE"}),
    "EARLY_TEMPO": frozenset({"ANGER", "HEMOKINESIS", "POMMEL_STRIKE", "TWIN_STRIKE", "UPPERCUT", "BLUDGEON", "IRON_WAVE", "BREAKTHROUGH", "HEADBUTT", "CINDER", "UNRELENTING", "FEED"}),
    "ENERGY": frozenset({"OFFERING", "BLOODLETTING", "PYRE", "CORRUPTION", "FORGOTTEN_RITUAL", "DRUM_OF_BATTLE"}),
    "DRAW": frozenset({"BATTLE_TRANCE", "BURNING_PACT", "DARK_EMBRACE", "SHRUG_IT_OFF", "POMMEL_STRIKE", "PILLAGE", "OFFERING", "VICIOUS"}),
    "DEFENSIVE_RELICS": _BASE_DEFENSIVE_RELICS | frozenset({"SELF_FORMING_CLAY", "DEMON_TONGUE"}),
    "CLASS_RELICS": frozenset({"CHARONS_ASHES", "PAPER_PHROG", "SELF_FORMING_CLAY", "DEMON_TONGUE", "RUINED_HELMET", "RED_SKULL", "BRIMSTONE"}),
}
IRONCLAD_POLICY = AdditiveCharacterPolicy(
    "IRONCLAD",
    terms={
        "map": _std_map_terms(0.60),
        "relic": _std_relic_terms(IRONCLAD_GROUPS["DEFENSIVE_RELICS"], IRONCLAD_GROUPS["CLASS_RELICS"]),
        "card_reward": (
            (defect_policy.skip_thick, 1.0),
            (defect_policy.duplicates, 1.0),
            (defect_policy.upgraded, 1.0),
            (_make_costly_curve(IRONCLAD_GROUPS["ENERGY"], 0.18), 0.7),
            (_make_damage_gap(IRONCLAD_GROUPS["EARLY_TEMPO"]), 1.0),
            (defect_policy.block_gap, 0.6),
            (_make_draw_gap(IRONCLAD_GROUPS["DRAW"], 5.0), 0.8),
            (_make_synergy("exhaust_engine", IRONCLAD_GROUPS["EXHAUST_PAYOFF"], IRONCLAD_GROUPS["EXHAUST_ENABLERS"], 4.0), 0.8),
            (_make_synergy("exhaust_enabler_synergy", IRONCLAD_GROUPS["EXHAUST_ENABLERS"], IRONCLAD_GROUPS["EXHAUST_PAYOFF"], 2.0), 0.6),
            (_make_synergy("strength_engine", IRONCLAD_GROUPS["STRENGTH_PAYOFF"], IRONCLAD_GROUPS["STRENGTH_MAKERS"], 2.0), 0.8),
            (_make_synergy("vuln_engine", IRONCLAD_GROUPS["VULN_PAYOFF"], IRONCLAD_GROUPS["VULN_MAKERS"], 3.0), 0.6),
            (_make_synergy("self_hp_engine", IRONCLAD_GROUPS["SELF_HP_PAYOFF"], IRONCLAD_GROUPS["SELF_HP_MAKERS"], 3.0), 0.6),
            (_make_synergy("block_engine", IRONCLAD_GROUPS["BLOCK_PAYOFF"], IRONCLAD_GROUPS["BLOCK_MAKERS"], 4.0), 0.8),
            (_make_early_skip(11), 0.7),
        ),
    },
    groups=IRONCLAD_GROUPS,
    early_skip_line=11,
)

# ---------------------------------------------------------------------------
# 3. REGENT
# ---------------------------------------------------------------------------
REGENT_GROUPS: dict[str, frozenset[str]] = {
    "STAR_MAKERS": frozenset({"VENERATE", "GATHER_LIGHT", "GLOW", "HIDDEN_CACHE", "SOLAR_STRIKE", "SHINING_STRIKE", "GENESIS", "THE_SEALED_THRONE", "CONVERGENCE", "BIG_BANG", "KNOCKOUT_BLOW", "ROYAL_GAMBLE"}),
    "STAR_SPENDERS": frozenset({"ALIGNMENT", "ASTRAL_PULSE", "CLOAK_OF_STARS", "COMET", "CRESCENT_SPEAR", "DECISIONS_DECISIONS", "DEVASTATE", "DYING_STAR", "FALLING_STAR", "GAMMA_BLAST", "GUIDING_STAR", "METEOR_SHOWER", "NEUTRON_AEGIS", "PARTICLE_WALL", "QUASAR", "REFLECT", "RESONANCE", "SEVEN_STARS", "THE_SMITH"}),
    "STAR_PAYOFF": frozenset({"CHILD_OF_THE_STARS", "BLACK_HOLE", "CRESCENT_SPEAR", "RADIATE"}),
    "FORGE_MAKERS": frozenset({"WROUGHT_IN_WAR", "SPOILS_OF_BATTLE", "REFINE_BLADE", "BULWARK", "FURNACE", "BEAT_INTO_SHAPE", "BIG_BANG", "CONQUEROR", "SEEKING_EDGE", "SUMMON_FORTH", "THE_SMITH"}),
    "FORGE_PAYOFF": frozenset({"PARRY", "SWORD_SAGE", "SEEKING_EDGE", "CONQUEROR", "SUMMON_FORTH"}),
    "CREATE_MAKERS": frozenset({"MANIFEST_AUTHORITY", "QUASAR", "SPECTRUM_SHIFT", "BUNDLE_OF_JOY", "BEGONE", "CHARGE", "GUARDS", "COLLISION_COURSE", "CRASH_LANDING"}),
    "CREATE_PAYOFF": frozenset({"ARSENAL", "PILLAR_OF_CREATION", "SUPERMASSIVE", "HEIRLOOM_HAMMER"}),
    "EARLY_TEMPO": frozenset({"SOLAR_STRIKE", "SHINING_STRIKE", "WROUGHT_IN_WAR", "GUIDING_STAR", "PHOTON_CUT", "CRUSH_UNDER", "CRESCENT_SPEAR", "CELESTIAL_MIGHT", "COLLISION_COURSE", "GAMMA_BLAST", "HEGEMONY"}),
    "ENERGY": frozenset({"ALIGNMENT", "CONVERGENCE", "ORBIT", "HEGEMONY", "REFINE_BLADE", "VOID_FORM", "BIG_BANG"}),
    "DRAW": frozenset({"GLOW", "GLIMMER", "PHOTON_CUT", "PROPHESIZE", "SPOILS_OF_BATTLE", "FOREGONE_CONCLUSION", "PALE_BLUE_DOT", "GUIDING_STAR"}),
    "DEFENSIVE_RELICS": _BASE_DEFENSIVE_RELICS | frozenset({"GALACTIC_DUST", "REGALITE"}),
    "CLASS_RELICS": frozenset({"GALACTIC_DUST", "LUNAR_PASTRY", "MINI_REGENT", "FENCING_MANUAL", "REGALITE", "ORANGE_DOUGH", "VITRUVIAN_MINION"}),
}
REGENT_POLICY = AdditiveCharacterPolicy(
    "REGENT",
    terms={
        "map": _std_map_terms(0.60),
        "relic": _std_relic_terms(REGENT_GROUPS["DEFENSIVE_RELICS"], REGENT_GROUPS["CLASS_RELICS"]),
        "card_reward": (
            (defect_policy.skip_thick, 1.0),
            (defect_policy.duplicates, 1.0),
            (defect_policy.upgraded, 1.0),
            (_make_costly_curve(REGENT_GROUPS["ENERGY"], 0.15), 0.7),
            (_make_damage_gap(REGENT_GROUPS["EARLY_TEMPO"]), 1.0),
            (defect_policy.block_gap, 0.6),
            (_make_draw_gap(REGENT_GROUPS["DRAW"], 5.0), 0.8),
            (_make_gap("star_gap", REGENT_GROUPS["STAR_MAKERS"], 4.0), 0.8),
            (_make_synergy("star_engine", REGENT_GROUPS["STAR_SPENDERS"] | REGENT_GROUPS["STAR_PAYOFF"], REGENT_GROUPS["STAR_MAKERS"], 4.0), 0.8),
            (_make_synergy("forge_engine", REGENT_GROUPS["FORGE_PAYOFF"], REGENT_GROUPS["FORGE_MAKERS"], 3.0), 0.8),
            (_make_synergy("create_engine", REGENT_GROUPS["CREATE_PAYOFF"], REGENT_GROUPS["CREATE_MAKERS"], 3.0), 0.6),
            (_make_early_skip(11), 0.7),
        ),
    },
    groups=REGENT_GROUPS,
    early_skip_line=11,
)

# ---------------------------------------------------------------------------
# 4. NECROBINDER
# ---------------------------------------------------------------------------
NECROBINDER_GROUPS: dict[str, frozenset[str]] = {
    "SUMMON_MAKERS": frozenset({"BODYGUARD", "AFTERLIFE", "CLEANSE", "DIRGE", "INVOKE", "LEGION_OF_BONE", "NECRO_MASTERY", "PULL_AGGRO", "REANIMATE", "SPUR", "DEVOUR_LIFE", "SIC_EM"}),
    "OSTY_PAYOFF": frozenset({"UNLEASH", "POKE", "FETCH", "FLATTEN", "HIGH_FIVE", "PROTECTOR", "RATTLE", "RIGHT_HAND_HAND", "SNAP", "SQUEEZE", "SIC_EM", "CALCIFY", "BONE_SHARDS", "SACRIFICE", "NECRO_MASTERY"}),
    "DOOM_MAKERS": frozenset({"BLIGHT_STRIKE", "COUNTDOWN", "DEATHBRINGER", "END_OF_DAYS", "NEGATIVE_PULSE", "NO_ESCAPE", "OBLIVION", "REAPER_FORM", "SCOURGE"}),
    "DOOM_PAYOFF": frozenset({"DEATHS_DOOR", "SHROUD", "TIMES_UP", "NO_ESCAPE", "END_OF_DAYS", "SLEIGHT_OF_FLESH"}),
    "SOUL_MAKERS": frozenset({"CAPTURE_SPIRIT", "DIRGE", "GLIMPSE_BEYOND", "GRAVE_WARDEN", "REAVE", "SEANCE", "SEVERANCE"}),
    "SOUL_PAYOFF": frozenset({"DEVOUR_LIFE", "HAUNT", "SOUL_STORM"}),
    "ETHEREAL_CARDS": frozenset({"DEFILE", "DEFY", "DEMESNE", "ENFEEBLING_TOUCH", "FEAR", "LETHALITY", "PARSE", "SEANCE", "CALL_OF_THE_VOID"}),
    "ETHEREAL_PAYOFF": frozenset({"BANSHEES_CRY", "EIDOLON", "PAGESTORM", "PULL_FROM_BELOW", "SPIRIT_OF_ASH", "VEILPIERCER"}),
    "EARLY_TEMPO": frozenset({"BLIGHT_STRIKE", "DEFILE", "FEAR", "FLATTEN", "GRAVEBLAST", "HIGH_FIVE", "REAVE", "SOW", "SNAP", "FETCH", "RATTLE", "SCOURGE", "SEVERANCE", "THE_SCYTHE"}),
    "ENERGY": frozenset({"WISP", "INVOKE", "DELAY", "FRIENDSHIP", "BORROWED_TIME", "NEUROSURGE", "DEMESNE"}),
    "DRAW": frozenset({"PARSE", "FETCH", "SCOURGE", "PAGESTORM", "NEUROSURGE", "DEMESNE", "DREDGE", "GRAVEBLAST"}),
    "DEFENSIVE_RELICS": _BASE_DEFENSIVE_RELICS | frozenset({"BONE_FLUTE", "UNDYING_SIGIL"}),
    "CLASS_RELICS": frozenset({"BONE_FLUTE", "FUNERARY_MASK", "BOOK_REPAIR_KNIFE", "UNDYING_SIGIL", "IVORY_TILE", "BIG_HAT", "BOOKMARK"}),
}
NECROBINDER_POLICY = AdditiveCharacterPolicy(
    "NECROBINDER",
    terms={
        "map": _std_map_terms(0.60),
        "relic": _std_relic_terms(NECROBINDER_GROUPS["DEFENSIVE_RELICS"], NECROBINDER_GROUPS["CLASS_RELICS"]),
        "card_reward": (
            (defect_policy.skip_thick, 1.0),
            (defect_policy.duplicates, 1.0),
            (defect_policy.upgraded, 1.0),
            (_make_costly_curve(NECROBINDER_GROUPS["ENERGY"], 0.16), 0.7),
            (_make_damage_gap(NECROBINDER_GROUPS["EARLY_TEMPO"]), 1.0),
            (defect_policy.block_gap, 0.6),
            (_make_draw_gap(NECROBINDER_GROUPS["DRAW"], 5.0), 0.8),
            (_make_synergy("summon_engine", NECROBINDER_GROUPS["OSTY_PAYOFF"], NECROBINDER_GROUPS["SUMMON_MAKERS"], 3.0), 0.8),
            (_make_synergy("doom_engine", NECROBINDER_GROUPS["DOOM_PAYOFF"], NECROBINDER_GROUPS["DOOM_MAKERS"], 3.0), 0.8),
            (_make_synergy("soul_engine", NECROBINDER_GROUPS["SOUL_PAYOFF"], NECROBINDER_GROUPS["SOUL_MAKERS"], 3.0), 0.6),
            (_make_synergy("ethereal_engine", NECROBINDER_GROUPS["ETHEREAL_PAYOFF"], NECROBINDER_GROUPS["ETHEREAL_CARDS"], 3.0), 0.6),
            (_make_early_skip(11), 0.7),
        ),
    },
    groups=NECROBINDER_GROUPS,
    early_skip_line=11,
)

# ---------------------------------------------------------------------------
# 5. FOOL
# ---------------------------------------------------------------------------
FOOL_GROUPS: dict[str, frozenset[str]] = {
    "SHOOT_MAKERS": frozenset({"FOOLISH_SHOT", "QUICK_SHOT", "RAIN_SHOT", "TWIN_SHOT", "TRICK_SHOT", "HOBBLING_SHOT", "HEAVY_SHOT", "BLOSSOM_SHOT", "MELODIC_SHOT", "REPEAT_SHOT", "SKY_SHOT", "DIVINE_SHOT", "BLOT_OUT_THE_SKY", "FLORESCENCE"}),
    "ARROW_PAYOFF": frozenset({"NOCK", "ARCHERY", "ARROW_STAB", "BRACE", "CHO_READY", "SHOW_OFF", "HONING", "QUIVER", "COVERING_FIRE", "DISLIKE_YOU", "EXPLOSIVE_ARROWS", "SERRATED_ARROWS", "WHISTLING_ARROWS", "QUIETUS", "LOCKED_IN", "CHO_FIRM", "WAH_HAMMER", "BOW_SMACK", "KI_HOP", "NAIL", "RECALL", "UPROOT", "WREST", "EPIC_RETRIEVAL", "YAH"}),
    "MELODY_MAKERS": frozenset({"WAH_BLAST", "WAH_CHO", "WAH_CHO_KI", "WAH_HAMMER", "WAH_KI", "WAH_SWEEP", "WAH_SYMPHONY", "WAH_TOUCH", "CHO_BARBS", "CHO_CHORUS", "CHO_FIRM", "CHO_KI", "CHO_LIMBS", "CHO_READY", "KI_CHANT", "KI_HOP", "KI_REST", "KI_VERSE", "KI_WHIP"}),
    "MELODY_PAYOFF": frozenset({"CODA", "HARMONIC_SHIELD", "LOST_LUTE", "LULLABY", "MELODIC_SHOT", "MOTIF", "RHYTHM_STRIKE", "SONG_PATH", "STEADY_CADENCE", "TUNE", "VIOLENT_CHORD", "CHO_CHORUS", "CHO_LIMBS", "WAH_BLAST", "WAH_SYMPHONY", "KI_REST", "KI_VERSE"}),
    "SADNESS_MAKERS": frozenset({"JEST", "MOURNING_BLOW", "RUMMAGE", "SORROWFUL_STRIKE", "VITRIOL", "ENNUI", "BRIGHTEN_UP", "SELF_DEPRECATE"}),
    "SADNESS_PAYOFF": frozenset({"ALL_IS_WELL", "ANGUISH", "ECSTASY", "GROWTH", "OPTIMISM", "PUNCH_OF_JOY"}),
    "EARLY_TEMPO": frozenset({"QUICK_SHOT", "TWIN_SHOT", "RAIN_SHOT", "HOBBLING_SHOT", "TRICK_SHOT", "WAH_CHO", "WAH_HAMMER", "WAH_TOUCH", "WAH_SWEEP", "KI_WHIP", "ARROW_STAB", "MOURNING_BLOW", "SKY_SHOT"}),
    "ENERGY": frozenset({"ENCORE", "KI_WHIP", "KI_REST", "BOW_SMACK", "EPIC_RETRIEVAL", "COMPOST", "YAH"}),
    "DRAW": frozenset({"DEEP_STRETCH", "KI_CHANT", "KI_HOP", "TRICK_SHOT", "RUMMAGE", "STEADY_CADENCE", "WREST", "ENCORE", "MOTIF", "WAH_CHO_KI"}),
    "DEFENSIVE_RELICS": _BASE_DEFENSIVE_RELICS | frozenset({"CONDUCTORS_BATON", "TWINE"}),
    "CLASS_RELICS": frozenset({"CONDUCTORS_BATON", "FERTILIZER", "TWINE", "WHITTLING_KNIFE", "OCARINA", "EXERCISE_MAT", "BIZARRE_LAMP"}),
}
FOOL_POLICY = AdditiveCharacterPolicy(
    "FOOL",
    terms={
        "map": _std_map_terms(0.62),
        "relic": _std_relic_terms(FOOL_GROUPS["DEFENSIVE_RELICS"], FOOL_GROUPS["CLASS_RELICS"]),
        "card_reward": (
            (defect_policy.skip_thick, 1.0),
            (defect_policy.duplicates, 1.0),
            (defect_policy.upgraded, 1.0),
            (_make_costly_curve(FOOL_GROUPS["ENERGY"], 0.15), 0.7),
            (_make_damage_gap(FOOL_GROUPS["EARLY_TEMPO"]), 1.0),
            (defect_policy.block_gap, 0.6),
            (_make_draw_gap(FOOL_GROUPS["DRAW"], 5.0), 0.8),
            (_make_synergy("arrow_engine", FOOL_GROUPS["ARROW_PAYOFF"], FOOL_GROUPS["SHOOT_MAKERS"], 4.0), 0.8),
            (_make_synergy("melody_engine", FOOL_GROUPS["MELODY_PAYOFF"], FOOL_GROUPS["MELODY_MAKERS"], 4.0), 0.8),
            (_make_synergy("sadness_engine", FOOL_GROUPS["SADNESS_PAYOFF"], FOOL_GROUPS["SADNESS_MAKERS"], 3.0), 0.8),
            (_make_early_skip(11), 0.7),
        ),
    },
    groups=FOOL_GROUPS,
    early_skip_line=11,
)

POLICIES: dict[str, Any] = {
    "DEFECT": defect_policy,
    "SILENT": SILENT_POLICY,
    "IRONCLAD": IRONCLAD_POLICY,
    "REGENT": REGENT_POLICY,
    "NECROBINDER": NECROBINDER_POLICY,
    "FOOL": FOOL_POLICY,
}

# ---------------------------------------------------------------------------
# Declarative character explainability metadata (for Plan 1 + Plan 4 + Plan 2)
# ---------------------------------------------------------------------------
CHARACTER_META: dict[str, dict[str, Any]] = {
    "SILENT": {
        "zh": "静默猎手",
        "en": "The Silent",
        "win_tag": "90%",
        "avg_elites": "6.8",
        "gauges": [
            ("上毒", "Poison", "POISON_MAKERS", 3),
            ("弃牌", "Discard", "DISCARD_MAKERS", 4),
        ],
        "strategy_zh": "90% 静默猎手靠「灵动步法/余像」稳防御 + 「毒雾/狡猾弃牌」高速过牌滚雪球，牌厚超 16 张即严格控厚跳过",
        "strategy_en": "The 90% Silent wins with Footwork/Afterimage defense plus Poison or Discard/Sly cycling, skipping strictly past 16 cards",
        "relic_synergy_zh": "静默核心联动遗物（强化毒/弃牌/小刀或忍者收益）",
        "relic_synergy_en": "Core Silent synergy relic (Poison/Discard/Shiv/Ninja)",
        "relic_short_zh": "静默核心",
        "relic_short_en": "Silent core",
        "synergy_terms": {
            "poison_engine": ("POISON_MAKERS", "上毒", "Poison", "毒系联动", "Poison syn", "如果你不打算走毒流、只靠小刀或直伤过关，可以跳过毒系收益牌。"),
            "shiv_engine": ("SHIV_MAKERS", "产小刀", "Shiv", "小刀联动", "Shiv syn", "如果你主打纯毒防反、牌库里很少打小刀，可以不拿小刀增益牌。"),
            "discard_sly_engine": ("DISCARD_MAKERS", "弃牌", "Discard", "弃牌触发", "Discard syn", "如果你牌库缺主动弃牌手段、担心狡猾/高费牌卡手，可以跳过。"),
            "discard_enabler_synergy": ("SLY_DISCARD_PAYOFF", "狡猾/弃牌收益", "Sly/Discard payoff", "配弃牌收益", "Discard enabler", "如果当前更缺即时输出或防御，可以暂缓补弃牌过牌件。"),
        },
    },
    "IRONCLAD": {
        "zh": "铁甲战士",
        "en": "The Ironclad",
        "win_tag": "91%",
        "avg_elites": "7.5",
        "gauges": [
            ("烧牌", "Exhaust", "EXHAUST_ENABLERS", 4),
            ("护甲/盾", "Block", "BLOCK_MAKERS", 4),
        ],
        "strategy_zh": "91% 铁甲战士靠「消耗过牌/护甲壁垒 + 易伤爆发」滚雪球，配合燃烧之血敢接精英，牌厚超 16 张严格控厚",
        "strategy_en": "The 91% Ironclad snowballs via Exhaust/Armor scaling + Vulnerable bursts, fighting elites aggressively with Burning Blood",
        "relic_synergy_zh": "铁甲核心联动遗物（强化消耗/易伤/力量或卖血体系）",
        "relic_synergy_en": "Core Ironclad synergy relic (Exhaust/Vulnerable/Strength)",
        "relic_short_zh": "铁甲核心",
        "relic_short_en": "Ironclad core",
        "synergy_terms": {
            "exhaust_engine": ("EXHAUST_ENABLERS", "烧牌", "Exhaust", "消耗联动", "Exhaust syn", "如果你这局走纯直伤不烧牌、牌库里没有烧牌手段，可以跳过消耗收益牌。"),
            "exhaust_enabler_synergy": ("EXHAUST_PAYOFF", "消耗收益", "Exhaust payoff", "配消耗引擎", "Exhaust enabler", "如果你手里还没有黑暗之拥/无惧疼痛，且不想冒烧错关键牌的风险，可跳过。"),
            "strength_engine": ("STRENGTH_MAKERS", "力量", "Strength", "力量多段", "Str payoff", "如果你靠壁垒/全身撞击打伤害、没拿力量牌，可以跳过多段攻击牌。"),
            "vuln_engine": ("VULN_MAKERS", "易伤", "Vulnerable", "易伤联动", "Vuln syn", "如果牌库上易伤不稳定或面对带人工制品的敌人，可谨慎考虑。"),
            "self_hp_engine": ("SELF_HP_MAKERS", "卖血", "Self-HP loss", "卖血联动", "HP-loss syn", "如果当前血线紧张不敢继续卖血，可以跳过卖血收益牌。"),
            "block_engine": ("BLOCK_MAKERS", "护甲/格挡", "Block/Armor", "盾流核心", "Block core", "如果你走快攻力量斩杀流、不打算叠高额格挡，可以放弃壁垒/撞击类牌。"),
        },
    },
    "REGENT": {
        "zh": "摄政王",
        "en": "The Regent",
        "win_tag": "89%",
        "avg_elites": "7.3",
        "gauges": [
            ("造牌", "Create", "CREATE_MAKERS", 3),
            ("产星", "Stars", "STAR_MAKERS", 4),
        ],
        "strategy_zh": "89% 摄政王主打「造牌无色联动（君权自授/光谱偏移+武器库）+ 星能运转」，前期抢节奏、牌厚超 16 张严格控厚",
        "strategy_en": "The 89% Regent leverages Card-Creation/Colorless engines plus Star generation while keeping the deck lean past 16 cards",
        "relic_synergy_zh": "摄政王核心联动遗物（强化星能/造牌或锻造体系）",
        "relic_synergy_en": "Core Regent synergy relic (Stars/Creation/Forge)",
        "relic_short_zh": "摄政核心",
        "relic_short_en": "Regent core",
        "synergy_terms": {
            "star_gap": ("STAR_MAKERS", "产星", "Star gen", "补产星", "Need Stars", "如果你牌库里几乎不带耗星牌、走纯造牌或物理节奏，可以少补产星牌。"),
            "star_engine": ("STAR_MAKERS", "产星", "Star gen", "星能联动", "Star payoff", "如果当前产星不稳定、担心高星耗牌卡手，可以先跳过耗星牌。"),
            "forge_engine": ("FORGE_MAKERS", "锻造", "Forge", "锻造联动", "Forge syn", "89% AI 较少硬走纯锻造流；除非你已有多张高频锻造件，否则可跳过。"),
            "create_engine": ("CREATE_MAKERS", "造牌/无色", "Card creation", "造牌联动", "Create syn", "如果你牌库里没有稳定造牌手段，武器库/创世之柱类牌会偏慢，可跳过。"),
        },
    },
    "NECROBINDER": {
        "zh": "死灵法师",
        "en": "The Necrobinder",
        "win_tag": "82%",
        "avg_elites": "6.8",
        "gauges": [
            ("虚无", "Ethereal", "ETHEREAL_CARDS", 3),
            ("召唤", "Summon", "SUMMON_MAKERS", 3),
        ],
        "strategy_zh": "82% 死灵法师核心围绕「高价值虚无牌（领域/致死性/违逆）+ 召唤/厄运控制」推进，牌厚超 16 张严格控厚",
        "strategy_en": "The 82% Necrobinder anchors on high-impact Ethereal cards (Demesne/Lethality/Defy) plus Summon/Doom control",
        "relic_synergy_zh": "死灵核心联动遗物（强化骨兽/虚无/厄运或灵魂体系）",
        "relic_synergy_en": "Core Necrobinder synergy relic (Osty/Ethereal/Doom/Soul)",
        "relic_short_zh": "死灵核心",
        "relic_short_en": "Necro core",
        "synergy_terms": {
            "summon_engine": ("SUMMON_MAKERS", "召唤", "Summon", "骨兽联动", "Osty syn", "如果你走纯厄运或虚无爆发、不太养骨兽血量，可以跳过骨兽配合牌。"),
            "doom_engine": ("DOOM_MAKERS", "厄运", "Doom", "厄运联动", "Doom syn", "如果你主要靠直伤和骨兽终结战斗、没拿上厄运牌，可以跳过厄运收益牌。"),
            "soul_engine": ("SOUL_MAKERS", "造魂", "Soul gen", "灵魂联动", "Soul syn", "如果牌库里很少产生灵魂牌，灵魂收益牌容易空转，可跳过。"),
            "ethereal_engine": ("ETHEREAL_CARDS", "虚无", "Ethereal", "虚无联动", "Ethereal syn", "如果你牌库虚无牌很少、不打算走虚无过牌/减费路线，可以跳过。"),
        },
    },
    "FOOL": {
        "zh": "愚者",
        "en": "The Fool",
        "win_tag": "74%",
        "avg_elites": "6.9",
        "gauges": [
            ("射击", "Shoot", "SHOOT_MAKERS", 4),
            ("旋律", "Melody", "MELODY_MAKERS", 4),
        ],
        "strategy_zh": "74% 愚者围绕「射击/瞄准拔箭 + 哇/啾/叽旋律联动 + 悲伤转化」构筑，按牌库已有主轴聚焦、避免杂糅变厚",
        "strategy_en": "The 74% Fool builds around Shoot/Arrow, Wah/Cho/Ki Melody, or Sadness synergies—staying focused to avoid deck bloat",
        "relic_synergy_zh": "愚者核心联动遗物（强化旋律/箭矢/拉伸或悲伤转化）",
        "relic_synergy_en": "Core Fool synergy relic (Melody/Arrows/Sadness)",
        "relic_short_zh": "愚者核心",
        "relic_short_en": "Fool core",
        "synergy_terms": {
            "arrow_engine": ("SHOOT_MAKERS", "射击", "Shoot", "箭矢联动", "Arrow syn", "如果你这局主打旋律或悲伤转化、牌库里射击牌很少，可以跳过箭矢配合牌。"),
            "melody_engine": ("MELODY_MAKERS", "哇/啾/叽旋律", "Melody", "旋律联动", "Melody syn", "如果你主走纯射击爆发、没凑哇/啾/叽体系，可以跳过旋律收益牌。"),
            "sadness_engine": ("SADNESS_MAKERS", "悲伤", "Sadness", "悲伤联动", "Sadness syn", "如果牌库里没有造悲伤手段、或不想承担手牌卡悲伤风险，可以跳过。"),
        },
    },
}
