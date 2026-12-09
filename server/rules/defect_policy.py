"""Locked Defect Standard A10 out-of-combat programmatic policy (PPL-TSC).

Exact parity with experiments/ooc-rules/defect/rules_defect.py + policy_core.py,
extended to return per-term additive attribution for real-time in-game explanations.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

FROST = frozenset({"COLD_SNAP", "COOLHEADED", "GLACIER", "CHILL", "ICE_LANCE"})
FOCUS = frozenset({"DEFRAGMENT", "BIASED_COGNITION"})
EARLY_TEMPO = frozenset({"BOOST_AWAY", "UPROAR", "BEAM_CELL", "ROCKET_PUNCH", "BALL_LIGHTNING", "FIGHT_THROUGH"})
ENERGY = frozenset({"TURBO", "CHARGE_BATTERY", "DOUBLE_ENERGY"})
DRAW = frozenset({"COOLHEADED", "COMPILE_DRIVER", "SKIM", "OVERCLOCK", "MACHINE_LEARNING", "FTL"})
ORB_PAYOFF = frozenset({"BARRAGE", "COMPILE_DRIVER", "CAPACITOR", "DEFRAGMENT", "COOLANT"})
STATUS_MAKERS = frozenset({"BOOST_AWAY", "FIGHT_THROUGH", "OVERCLOCK", "TURBO"})
STATUS_PAYOFF = frozenset({"FLAK_CANNON", "ITERATION", "ROCKET_PUNCH", "SMOKESTACK"})
DEFENSIVE_RELICS = frozenset({"LIZARD_TAIL", "ORICHALCUM", "ANCHOR", "FAKE_ANCHOR", "GORGET", "PANTOGRAPH"})
ORB_RELICS = frozenset({"DATA_DISK", "RUNIC_CAPACITOR", "GOLD_PLATED_CABLE", "INSERTER", "FROZEN_CORE"})
# Observed orb-related shop relics in v0.114.0 (used only for explanatory tags, not to alter locked scores)
ORB_RELICS_EXPLAIN = ORB_RELICS | frozenset({"GOLD_PLATED_CABLES", "EMOTION_CHIP", "METRONOME"})
RECOVERY_GIFTS = frozenset({"LARGE_CAPSULE", "NUTRITIOUS_OYSTER", "PAELS_BLOOD", "LOOMING_FRUIT"})
TEMPO_GIFTS = frozenset({"BOOMING_CONCH", "IRON_CLUB", "TOASTY_MITTENS", "CROSSBOW"})


def health(obs: Mapping[str, Any]) -> float:
    return float(obs.get("hp_frac") or 0.0)


def route(action: Mapping[str, Any]) -> Mapping[str, Any]:
    return action.get("route") or {}


def count_group(obs: Mapping[str, Any], group: frozenset[str]) -> int:
    deck = obs.get("deck_counts") or {}
    return sum(int(deck.get(card, 0)) for card in group)


def pick(action: Mapping[str, Any]) -> bool:
    return action.get("kind") == "pick"


def elite(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    line = float(thresholds.get("elite_health", 0.62))
    return float(action.get("point_type") == "Elite") * (health(obs) - line + 0.07 * min(2, int(obs.get("potion_count", 0))))


def rest_distance(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    distance = int(route(action).get("rest_dist", -1))
    return (1.0 - health(obs)) * (1.0 / (1.0 + distance) if distance >= 0 else 0.0)


def early_fight(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("point_type") == "Monster") * (1.0 if obs["act_index"] == 0 and obs["act_floor"] <= 5 else 0.25)


def unknown_room(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("point_type") == "Unknown") * (0.5 + 1.0 - health(obs))


def funded_shop(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    distance = int(route(action).get("shop_dist", -1))
    near = 1.0 if action.get("point_type") == "Shop" else (0.55 / (1.0 + distance) if distance >= 0 else 0.0)
    return near * (min(400, int(obs["gold"])) - float(thresholds.get("shop_gold", 155))) / 100.0


def boss_pressure(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return -float(min(8, max(0, int(route(action).get("fights_to_boss", -1))))) * (1.0 - health(obs))


def route_elites(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    count = int(route(action).get("n_elite", 0)) - int(action.get("point_type") == "Elite")
    readiness = min(1.0, max(0.0, (health(obs) - float(thresholds.get("route_health", 0.45))) / 0.35))
    return float(min(5, max(0, count))) * readiness * (1.0 if obs["act_index"] == 0 else 0.75)


def route_rests(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(min(5, max(0, int(route(action).get("n_rest", 0))))) * (1.25 - health(obs))


def elite_safety(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    metrics = route(action)
    if int(metrics.get("rest_dist", -1)) >= 0:
        elites = int(metrics.get("elites_to_rest", 0))
        fights = int(metrics.get("fights_to_rest", 0))
    else:
        elites = int(metrics.get("elites_to_boss", 0))
        fights = int(metrics.get("fights_to_boss", 0))
    pressure = min(2, max(0, elites)) + 0.25 * min(4, max(0, fights))
    return -pressure * max(0.0, float(thresholds.get("safe_health", 0.55)) - health(obs))


def shop_price(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return -max(0, int(action.get("price", 0))) / 100.0 if action.get("kind") == "shop_relic" else 0.0


def shop_removal(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    if action.get("kind") != "shop_removal":
        return 0.0
    basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
    weak_cards = min(2, int(obs.get("curse_status_count", 0)))
    return weak_cards + min(8, basics) / 8.0 - max(0, int(action.get("price", 0))) / 100.0


def shop_card_bargain(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], tiers: Mapping[str, Any]) -> float:
    name = action.get("card_name")
    if action.get("kind") != "shop_card" or not name:
        return 0.0
    by_act = tiers.get("card_reward", {}).get("beta", {}).get(str(obs["act_index"]), {})
    return (
        float(by_act.get(name, 0.0))
        + 0.5 * float(int(action.get("upgrade_level", 0)) > 0)
        - int(action.get("price", 0)) / 110.0
        - 0.35 * int(action.get("copies_in_deck", 0))
        - max(0, int(obs["deck_size"]) - 22) / 24.0
    )


def shop_potion(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    cond = action.get("kind") == "shop_potion" and int(obs["potion_count"]) < int(obs["potion_slots"])
    return float(cond) * (1.0 - health(obs))


def shop_defense(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    cond = action.get("kind") == "shop_relic" and action.get("relic_name") in DEFENSIVE_RELICS
    return float(cond) * (1.0 - health(obs))


def shop_orb(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("kind") == "shop_relic" and action.get("relic_name") in ORB_RELICS)


def ancient_health(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    cond = obs.get("sub_domain") == "ancient_event" and action.get("relic_name") in RECOVERY_GIFTS
    return float(cond) * (1.0 - health(obs))


def ancient_tempo(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    cond = obs.get("sub_domain") == "ancient_event" and action.get("relic_name") in TEMPO_GIFTS
    return float(cond) * max(0, 26 - int(obs["deck_size"])) / 15.0


def skip_thick(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    line = float(thresholds.get("deck_line", 18))
    return float(action.get("alt") == "SKIP") * (int(obs["deck_size"]) - line) / 10.0


def duplicates(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return -float(min(3, int(action.get("copies_in_deck", 0)))) if pick(action) else 0.0


def upgraded(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(pick(action) and int(action.get("upgrade_level", 0)) > 0)


def costly_curve(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    density = max(0.0, int(obs.get("cost2plus_count", 0)) / max(1, int(obs["deck_size"])) - 0.15)
    if action.get("card_name") in ENERGY:
        return density * 5.0
    return -density * 5.0 if pick(action) and int(action.get("energy_cost", 0)) >= 2 else 0.0


def damage_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    cond = action.get("card_name") in EARLY_TEMPO and obs["act_index"] == 0
    return float(cond) * max(0.0, 1.0 - count_group(obs, EARLY_TEMPO) / 4.0)


def block_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(bool((action.get("catalog_flags") or {}).get("gains_block"))) * (1.0 - health(obs))


def draw_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    draw = action.get("card_name") in DRAW or bool((action.get("catalog_flags") or {}).get("has_draw_var"))
    return float(draw) * max(0.0, 1.0 - count_group(obs, DRAW) * 5.0 / max(1, int(obs["deck_size"])))


def frost_gap(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("card_name") in FROST) * max(0.0, 1.0 - count_group(obs, FROST) / 4.0)


def focus_engine(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("card_name") in FOCUS) * min(1.0, count_group(obs, FROST) / 3.0)


def orb_engine(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("card_name") in ORB_PAYOFF) * min(1.0, (count_group(obs, FROST) + count_group(obs, FOCUS)) / 5.0)


def frost_payoff(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    return float(action.get("card_name") == "ICE_LANCE") * min(1.0, count_group(obs, FROST) / 3.0)


def status_engine(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    if action.get("card_name") not in STATUS_PAYOFF:
        return 0.0
    aeonglass = "AEONGLASS_BOSS" in (obs.get("boss_name"), obs.get("second_boss_name"))
    return min(1.0, count_group(obs, STATUS_MAKERS) / 4.0) + 0.75 * float(aeonglass)


def early_skip(obs: Mapping[str, Any], action: Mapping[str, Any], thresholds: Mapping[str, Any], _tiers: Mapping[str, Any]) -> float:
    if obs["act_index"] != 0 or obs["act_floor"] < 4 or action.get("alt") != "SKIP":
        return 0.0
    return min(1.0, max(0.0, (int(obs["deck_size"]) - 11) / 5.0))


TermFn = Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], float]

TERMS: dict[str, tuple[tuple[TermFn, float], ...]] = {
    "map": (
        (elite, 3.0),
        (rest_distance, 1.0),
        (early_fight, 0.5),
        (unknown_room, 0.5),
        (funded_shop, 0.5),
        (route_elites, 0.7),
        (route_rests, 0.4),
        (elite_safety, 1.5),
        (boss_pressure, 0.25),
    ),
    "relic": (
        (shop_price, 0.8),
        (shop_removal, 1.0),
        (shop_potion, 0.5),
        (shop_card_bargain, 1.0),
        (shop_defense, 0.5),
        (shop_orb, 0.5),
        (ancient_health, 0.5),
        (ancient_tempo, 0.5),
    ),
    "card_reward": (
        (skip_thick, 1.0),
        (duplicates, 1.0),
        (upgraded, 1.0),
        (costly_curve, 0.7),
        (damage_gap, 1.0),
        (block_gap, 0.6),
        (draw_gap, 0.8),
        (frost_gap, 0.8),
        (focus_engine, 0.6),
        (orb_engine, 0.6),
        (frost_payoff, 0.6),
        (status_engine, 0.8),
        (early_skip, 0.7),
    ),
}


def entity_key(domain: str, obs: Mapping[str, Any], action: Mapping[str, Any]) -> str | None:
    if domain == "card_reward" and action.get("kind") == "pick":
        return action.get("card_name")
    if domain == "relic" and action.get("kind") in {"relic", "shop_relic"}:
        name = action.get("relic_name")
        if name:
            return name
        if obs.get("event_name") and action.get("option_key"):
            return f"{obs['event_name']}/{action['option_key']}"
    return None


def default_offset(
    domain: str,
    obs: Mapping[str, Any],
    action: Mapping[str, Any],
    shop_offsets: Mapping[str, float] | None = None,
) -> float:
    if domain == "card_reward":
        if action.get("kind") == "alt":
            return 0.0 if action.get("alt") == "SKIP" else -2.0
        return 0.0 if action.get("kind") == "pick" else -4.0
    if domain == "relic":
        if obs.get("sub_domain") == "shop_relic":
            if shop_offsets is not None:
                return float(shop_offsets.get(action.get("kind", ""), -3.0))
            return float(
                {"shop_relic": -1.0, "shop_removal": 0.2, "proceed": 0.0, "shop_card": -0.7, "shop_potion": -1.2}.get(
                    action.get("kind", ""), -3.0
                )
            )
        return 0.0 if action.get("kind") == "relic" else -4.0
    return 0.0


def evaluate(domain: str, obs: Mapping[str, Any], tiers: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Compute exact total utility and per-term weighted contributions for each eligible candidate."""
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
        for fn, initial in TERMS[domain]:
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
