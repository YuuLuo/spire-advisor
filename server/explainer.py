"""Real-time explainability engine for SpireAdvisor.

Uses ONLY public OBS frame state (strictly fair-play, zero extra model calls, < 1 ms).
For characters with a distilled PPL-TSC rule pack (currently DEFECT), computes exact
per-term rule attributions and translates the top decision drivers into concise,
player-friendly explanations — including honest disagreement callouts when the neural
network AI and the distilled rules prefer different actions.

For other characters and screens (Rest, Combat, generic Events, Rewards), surfaces
transparent factual cues (UXGuard triggers, route reachability, HP/deck/price facts,
and AI confidence) without fabricating unsupported rules.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from typing import Any, Mapping, Sequence

import numpy as np

from rules import CharacterRulePack, defect_policy, display_name, load_character_pack
from spire.proto import Frame
from spire.schema import (
    ActionCol as A,
    CardCol as C,
    G,
    ItemZone,
    Kind,
    MapEdgeCol,
    MapNodeCol as M,
    OPTION_KEY_VOCAB,
    OptionCol as O,
    OptionKind,
    PotionCol,
    RefCategory,
    RefCol,
    RelicCol,
    RouteCol,
    SeatCol as S,
    StructRefCol,
    StructRefRole,
    Table,
    Verb,
    Zone,
)
from spire.vocab import Catalog, Vocab

log = logging.getLogger("advisor_explainer")

SHOP_KIND = {
    "CHARACTER_CARD": "shop_card",
    "COLORLESS_CARD": "shop_card",
    "CARD_REMOVAL": "shop_removal",
    "POTION": "shop_potion",
    "RELIC": "shop_relic",
}
DOMAIN_BY_KIND = {
    Kind.MAP: ("map", None),
    Kind.CARD_REWARD: ("card_reward", None),
    Kind.EVENT: ("relic", "ancient_event"),
    Kind.TREASURE: ("relic", "treasure"),
    Kind.SHOP: ("relic", "shop_relic"),
}
CARD_FLAGS = (
    "gains_block",
    "costs_x",
    "star_x",
    "can_be_generated_in_combat",
    "is_basic_strike_or_defend",
    "has_turn_end_in_hand_effect",
)

POINT_TYPE_ZH = {
    "Elite": "精英",
    "RestSite": "火堆",
    "Shop": "商店",
    "Monster": "普通战",
    "Unknown": "问号",
    "Treasure": "宝箱",
    "Boss": "Boss",
    "Ancient": "先古",
}
POINT_TYPE_EN = {
    "Elite": "Elite",
    "RestSite": "Rest",
    "Shop": "Shop",
    "Monster": "Combat",
    "Unknown": "Unknown",
    "Treasure": "Treasure",
    "Boss": "Boss",
    "Ancient": "Ancient",
}


class FrameFeatureExtractor:
    """Extracts public out-of-combat features directly from a parsed SpireHost Frame."""

    def __init__(self, vocab: Vocab, catalog: Catalog | None) -> None:
        self.vocab = vocab
        self.catalog = catalog
        self.relic_key = self._safe_vocab_id("event_option_key", "RELIC_OPTION")
        self.shop_relic = self._safe_vocab_id("shop_section", "RELIC")
        self.pt_ids = {
            name: self._safe_vocab_id("enum:MapPointType", val)
            for name, val in (
                ("rest", "RestSite"),
                ("shop", "Shop"),
                ("elite", "Elite"),
                ("monster", "Monster"),
                ("unknown", "Unknown"),
            )
        }

    def _safe_vocab_id(self, cat: str, entry: str) -> int:
        try:
            return int(self.vocab.id(cat, entry))
        except Exception:
            return -1

    def name(self, category: str, vocab_id: int) -> str | None:
        vid = int(vocab_id)
        if vid < 2:
            return None
        try:
            return self.vocab.name(category, vid)
        except Exception:
            return None

    def catalog_entry(self, category: str, vocab_id: int, level: int = 0) -> dict[str, Any]:
        if self.catalog is None:
            return {}
        try:
            return self.catalog.entry(category, int(vocab_id), int(level)) or {}
        except Exception:
            return {}

    @staticmethod
    def classification(frame: Frame) -> tuple[str, str | None] | None:
        if frame.gvals[G.IN_COMBAT]:
            return None
        return DOMAIN_BY_KIND.get(Kind(int(frame.gvals[G.KIND])))

    def classify(self, frame: Frame, legal_rows: Sequence[int]) -> tuple[str, str | None, tuple[int, ...], tuple[int, ...]] | None:
        classification = self.classification(frame)
        if classification is None or not legal_rows:
            return None
        domain, sub_domain = classification
        legal = tuple(int(i) for i in legal_rows)
        rows = frame.actions
        if domain == "map":
            targets = tuple(i for i in legal if int(rows[i, A.VERB]) == int(Verb.TRAVEL))
            return (domain, sub_domain, legal, targets) if len(targets) >= 2 else None
        options = frame.table(Table.OPTIONS)
        option_rows = [
            options[int(rows[i, A.SRC_ROW])]
            for i in legal
            if int(rows[i, A.VERB]) == int(Verb.CHOOSE_OPTION)
            and int(rows[i, A.SRC_TABLE]) == int(Table.OPTIONS)
            and 0 <= int(rows[i, A.SRC_ROW]) < len(options)
        ]
        if domain == "card_reward":
            has_card_choices = any(int(rows[i, A.VERB]) == int(Verb.PICK_OFFER_CARD) for i in legal)
            has_card_choices |= any(int(o[O.KIND]) == int(OptionKind.CARD_REWARD_ALT) for o in option_rows)
            return (domain, sub_domain, legal, legal) if len(legal) >= 2 and has_card_choices else None
        if sub_domain == "ancient_event":
            gain_rows = self.structured_gains(frame)
            count = 0
            for i in legal:
                option_id = int(rows[i, A.SRC_ROW])
                if (
                    int(rows[i, A.VERB]) != int(Verb.CHOOSE_OPTION)
                    or int(rows[i, A.SRC_TABLE]) != int(Table.OPTIONS)
                    or not (0 <= option_id < len(options))
                ):
                    continue
                option = options[option_id]
                if int(option[O.KIND]) == int(OptionKind.EVENT_OPTION) and (
                    int(option[O.KEY_ID]) == self.relic_key
                    or int(option[O.REF_TABLE]) == int(Table.RELICS)
                    or option_id in gain_rows
                ):
                    count += 1
            return (domain, sub_domain, legal, legal) if count >= 2 else None
        if sub_domain == "treasure":
            count = sum(int(o[O.KIND]) == int(OptionKind.TREASURE_RELIC) for o in option_rows)
            return (domain, sub_domain, legal, legal) if count >= 2 else None
        count = sum(
            int(o[O.KIND]) == int(OptionKind.SHOP_ENTRY) and int(o[O.KEY_ID]) == self.shop_relic
            for o in option_rows
        )
        return (domain, sub_domain, legal, legal) if count >= 1 else None

    def state(self, frame: Frame) -> dict[str, Any]:
        g = frame.gvals
        actor = int(g[G.ACTING_SEAT])
        seats = frame.table(Table.SEATS)
        if len(seats) == 0:
            return dict(
                act_index=int(g[G.ACT_INDEX]),
                act_floor=int(g[G.ACT_FLOOR]),
                total_floor=int(g[G.TOTAL_FLOOR]),
                hp=0,
                max_hp=0,
                hp_frac=0.0,
                gold=0,
                potion_count=0,
                potion_slots=0,
                deck_size=0,
                combats_won=int(g[G.COMBATS_WON]),
                elites_won=int(g[G.ELITES_WON]),
                boss_name=self.name("encounter", int(g[G.BOSS_ENCOUNTER])),
                second_boss_name=self.name("encounter", int(g[G.SECOND_BOSS_ENCOUNTER])),
                relic_count=0,
                relics=[],
            )
        actor = actor if 0 <= actor < len(seats) else 0
        seat = seats[actor]
        owned = frame.table(Table.RELICS)
        relics = [
            self.name("relic", int(row[RelicCol.RELIC_ID]))
            for row in owned
            if int(row[RelicCol.SEAT]) == actor and int(row[RelicCol.ZONE]) == int(ItemZone.OWNED)
        ]
        potions = frame.table(Table.POTIONS)
        potion_count = int(
            np.count_nonzero(
                (potions[:, PotionCol.SEAT] == actor)
                & (potions[:, PotionCol.ZONE] == int(ItemZone.OWNED))
                & (potions[:, PotionCol.POTION_ID] >= 2)
            )
        ) if len(potions) else 0
        hp, max_hp = int(seat[S.HP]), int(seat[S.MAX_HP])
        return dict(
            act_index=int(g[G.ACT_INDEX]),
            act_floor=int(g[G.ACT_FLOOR]),
            total_floor=int(g[G.TOTAL_FLOOR]),
            hp=hp,
            max_hp=max_hp,
            hp_frac=hp / max_hp if max_hp > 0 else 0.0,
            gold=int(seat[S.GOLD]),
            potion_count=potion_count,
            potion_slots=int(seat[S.POTION_SLOTS]),
            deck_size=int(seat[S.DECK_COUNT]),
            combats_won=int(g[G.COMBATS_WON]),
            elites_won=int(g[G.ELITES_WON]),
            boss_name=self.name("encounter", int(g[G.BOSS_ENCOUNTER])),
            second_boss_name=self.name("encounter", int(g[G.SECOND_BOSS_ENCOUNTER])),
            relic_count=len(relics),
            relics=relics,
        )

    def deck(self, frame: Frame) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        types: Counter[str | None] = Counter()
        stats: Counter[str] = Counter()
        cost_sum = 0
        actor = int(frame.gvals[G.ACTING_SEAT])
        for row in frame.table(Table.CARDS):
            if int(row[C.ZONE]) != int(Zone.DECK) or int(row[C.SEAT]) != actor:
                continue
            card_id, level, n = int(row[C.CARD_ID]), int(row[C.UPGRADE_LEVEL]), int(row[C.COUNT])
            name = self.name("card", card_id)
            counts[name or "<UNK>"] += n
            entry = self.catalog_entry("card", card_id, level)
            types[entry.get("type")] += n
            cost = int(row[C.ENERGY_COST])
            if cost >= 0 and not entry.get("costs_x"):
                stats["fixed_cost_count"] += n
                if cost == 0:
                    stats["cost0_count"] += n
                if cost >= 2:
                    stats["cost2plus_count"] += n
                cost_sum += n * cost
            if level > 0:
                stats["upgraded_count"] += n
            if entry.get("is_basic_strike_or_defend"):
                tags = entry.get("tags", [])
                if "Strike" in tags:
                    stats["basic_strike_count"] += n
                if "Defend" in tags:
                    stats["basic_defend_count"] += n
        fixed = stats["fixed_cost_count"]
        return dict(
            deck_counts=dict(counts),
            attack_count=types["Attack"],
            skill_count=types["Skill"],
            power_count=types["Power"],
            curse_status_count=types["Curse"] + types["Status"],
            basic_strike_count=stats["basic_strike_count"],
            basic_defend_count=stats["basic_defend_count"],
            upgraded_count=stats["upgraded_count"],
            avg_cost=cost_sum / fixed if fixed else None,
            cost0_count=stats["cost0_count"],
            cost2plus_count=stats["cost2plus_count"],
        )

    def _compute_route_fallback(self, frame: Frame) -> dict[int, dict[str, int]]:
        """Pure-Python BFS fallback for legacy frames without trailer Table.ROUTE."""
        nodes = frame.table(Table.MAP_NODES)
        edges = frame.table(Table.MAP_EDGES)
        n_nodes = len(nodes)
        if n_nodes == 0:
            return {}
        adj: list[list[int]] = [[] for _ in range(n_nodes)]
        for e in edges:
            u, v = int(e[MapEdgeCol.FROM_NODE]), int(e[MapEdgeCol.TO_NODE])
            if 0 <= u < n_nodes and 0 <= v < n_nodes:
                adj[u].append(v)
        max_row = int(nodes[:, M.ROW].max())
        pt_rest = self.pt_ids["rest"]
        pt_shop = self.pt_ids["shop"]
        pt_elite = self.pt_ids["elite"]
        pt_monster = self.pt_ids["monster"]
        pt_unknown = self.pt_ids["unknown"]

        out: dict[int, dict[str, int]] = {}
        for start in range(n_nodes):
            # BFS from start
            dist = {start: 0}
            q: deque[int] = deque([start])
            visited: list[int] = []
            while q:
                u = q.popleft()
                visited.append(u)
                du = dist[u]
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = du + 1
                        q.append(v)
            rest_dist = -1
            shop_dist = -1
            n_rest = n_shop = n_elite = n_unknown = 0
            for u in visited:
                pt = int(nodes[u, M.POINT_TYPE])
                d = dist[u]
                if pt == pt_rest:
                    n_rest += 1
                    if rest_dist < 0 or d < rest_dist:
                        rest_dist = d
                elif pt == pt_shop:
                    n_shop += 1
                    if shop_dist < 0 or d < shop_dist:
                        shop_dist = d
                elif pt == pt_elite:
                    n_elite += 1
                elif pt == pt_unknown:
                    n_unknown += 1

            # Minimum fights / elites along paths to boss & to nearest rest
            # Topological order by row
            order = sorted(visited, key=lambda u: int(nodes[u, M.ROW]))
            elites_to_boss_dp: dict[int, int] = {}
            fights_to_boss_dp: dict[int, int] = {}
            elites_to_rest_dp: dict[int, int] = {}
            fights_to_rest_dp: dict[int, int] = {}
            INF = 999
            for u in reversed(order):
                pt = int(nodes[u, M.POINT_TYPE])
                is_e = 1 if pt == pt_elite else 0
                is_f = 1 if pt in (pt_elite, pt_monster) else 0
                outs = [v for v in adj[u] if v in dist]
                if not outs:
                    elites_to_boss_dp[u] = is_e
                    fights_to_boss_dp[u] = is_f
                else:
                    elites_to_boss_dp[u] = is_e + min(elites_to_boss_dp[v] for v in outs)
                    fights_to_boss_dp[u] = is_f + min(fights_to_boss_dp[v] for v in outs)
                if pt == pt_rest:
                    elites_to_rest_dp[u] = 0
                    fights_to_rest_dp[u] = 0
                elif not outs:
                    elites_to_rest_dp[u] = INF
                    fights_to_rest_dp[u] = INF
                else:
                    elites_to_rest_dp[u] = is_e + min(elites_to_rest_dp[v] for v in outs)
                    fights_to_rest_dp[u] = is_f + min(fights_to_rest_dp[v] for v in outs)

            er = elites_to_rest_dp.get(start, INF)
            fr = fights_to_rest_dp.get(start, INF)
            out[start] = {
                "owner_row": start,
                "rows_to_boss": max(0, max_row - int(nodes[start, M.ROW])),
                "rest_dist": rest_dist,
                "shop_dist": shop_dist,
                "elites_to_rest": er if er < INF else -1,
                "fights_to_rest": fr if fr < INF else -1,
                "elites_to_boss": elites_to_boss_dp.get(start, 0),
                "fights_to_boss": fights_to_boss_dp.get(start, 0),
                "n_rest": n_rest,
                "n_shop": n_shop,
                "n_elite": n_elite,
                "n_unknown": n_unknown,
            }
        return out

    def map_routes(self, frame: Frame) -> dict[int, dict[str, int]]:
        routes = frame.route
        if routes is not None and len(routes) > 0:
            return {
                int(r[0]): {col.name.lower(): int(r[col]) for col in RouteCol}
                for r in routes
            }
        return self._compute_route_fallback(frame)

    def map_candidate(self, frame: Frame, src: int, routes: Mapping[int, dict[str, int]]) -> dict[str, Any]:
        nodes = frame.table(Table.MAP_NODES)
        if not (0 <= src < len(nodes)):
            return dict(kind="travel", row=-1, col=-1, point_type=None, route=routes.get(src))
        node = nodes[src]
        return dict(
            kind="travel",
            row=int(node[M.ROW]),
            col=int(node[M.COL]),
            point_type=self.name("enum:MapPointType", int(node[M.POINT_TYPE])),
            route=routes.get(src),
        )

    def card_candidate(self, frame: Frame, src: int, deck_counts: Mapping[str, int]) -> dict[str, Any]:
        cards = frame.table(Table.CARDS)
        if not (0 <= src < len(cards)):
            return dict(
                kind="pick",
                card_name=None,
                upgrade_level=0,
                card_type=None,
                rarity=None,
                energy_cost=0,
                copies_in_deck=0,
                catalog_flags={},
            )
        card = cards[src]
        card_id, level = int(card[C.CARD_ID]), int(card[C.UPGRADE_LEVEL])
        name = self.name("card", card_id)
        entry = self.catalog_entry("card", card_id, level)
        variables = set(entry.get("vars", ()))
        keywords = entry.get("keywords", [])
        flags = {flag: entry.get(flag) for flag in CARD_FLAGS}
        flags.update(
            keywords=keywords,
            tags=entry.get("tags", []),
            has_damage_var=bool(variables & {"Damage", "CalculatedDamage"}),
            has_draw_var=bool(variables & {"Cards", "CardsDrawn", "Draw", "DrawCards"}),
            is_power=entry.get("type") == "Power",
            exhaust="Exhaust" in keywords,
        )
        return dict(
            kind="pick",
            card_name=name,
            upgrade_level=level,
            card_type=entry.get("type"),
            rarity=entry.get("rarity"),
            energy_cost=int(card[C.ENERGY_COST]),
            copies_in_deck=int(deck_counts.get(name or "<UNK>", 0)),
            catalog_flags=flags,
        )

    @staticmethod
    def structured_gains(frame: Frame) -> dict[int, list[int]]:
        gains: dict[int, list[int]] = defaultdict(list)
        table = frame.struct_refs
        if table is not None:
            for row in table:
                if (
                    int(row[StructRefCol.OWNER_TABLE]) == int(Table.OPTIONS)
                    and int(row[StructRefCol.ROLE]) == int(StructRefRole.EVENT_GAIN_RELIC)
                ):
                    gains[int(row[StructRefCol.OWNER_ROW])].append(int(row[StructRefCol.VOCAB_ID]))
        return gains

    def relic_option(self, frame: Frame, src: int, option: Any, gains: Mapping[int, list[int]]) -> dict[str, Any]:
        sources: dict[str, list[int]] = {}
        if int(option[O.REF_TABLE]) == int(Table.RELICS):
            relics = frame.table(Table.RELICS)
            rrow = int(option[O.REF_ROW])
            if 0 <= rrow < len(relics):
                sources["relics"] = [int(relics[rrow, RelicCol.RELIC_ID])]
        if gains.get(src):
            sources["struct_ref"] = list(gains[src])
        if not sources and (
            int(option[O.KIND]) != int(OptionKind.EVENT_OPTION) or int(option[O.KEY_ID]) == self.relic_key
        ):
            off, count = int(option[O.REF_OFF]), int(option[O.REF_CNT])
            refs_tab = frame.table(Table.REFS)
            refs = refs_tab[off : off + count] if count and off + count <= len(refs_tab) else ()
            if len(refs) and int(refs[0][RefCol.CATEGORY]) == int(RefCategory.RELIC):
                sources["refs"] = [int(refs[0][RefCol.VOCAB_ID])]
        names = list(
            dict.fromkeys(
                name
                for ids in sources.values()
                for value in ids
                if (name := self.name("relic", value)) is not None
            )
        )
        return dict(relic_name=names[0] if names else None, relic_names=names)

    def build_obs(
        self,
        frame: Frame,
        decision: tuple[str, str | None, tuple[int, ...], tuple[int, ...]],
    ) -> dict[str, Any]:
        domain, sub_domain, legal, targets = decision
        state = self.state(frame)
        obs: dict[str, Any] = dict(domain=domain, **state)
        routes: dict[int, dict[str, int]] = {}
        if domain == "map":
            routes = self.map_routes(frame)
        if domain == "card_reward" or sub_domain == "shop_relic":
            obs.update(self.deck(frame))
        if sub_domain:
            obs["sub_domain"] = sub_domain
        gains = self.structured_gains(frame) if sub_domain == "ancient_event" else {}
        if sub_domain == "ancient_event":
            event_id = int(frame.gvals[G.EVENT_ID])
            obs["event_name"] = self.name("event", event_id)
            obs["event_page"] = self.name("event_page", int(frame.gvals[G.EVENT_PAGE_KEY]))
            obs["is_ancient"] = bool(self.catalog_entry("event", event_id).get("is_ancient"))

        obs["override_eligible_indices"] = list(targets)
        candidates: list[dict[str, Any]] = []
        options_tab = frame.table(Table.OPTIONS)
        potions_tab = frame.table(Table.POTIONS)
        for i in legal:
            action = frame.actions[i]
            verb, src = Verb(int(action[A.VERB])), int(action[A.SRC_ROW])
            choice: dict[str, Any] = dict(action_idx=i, verb=verb.name, kind=verb.name.lower())
            if domain == "map" and verb == Verb.TRAVEL:
                choice.update(self.map_candidate(frame, src, routes))
            elif domain == "card_reward" and verb == Verb.PICK_OFFER_CARD:
                choice.update(self.card_candidate(frame, src, obs["deck_counts"]))
            elif verb == Verb.CHOOSE_OPTION and int(action[A.SRC_TABLE]) == int(Table.OPTIONS) and 0 <= src < len(options_tab):
                option = options_tab[src]
                okind = OptionKind(int(option[O.KIND]))
                category = OPTION_KEY_VOCAB.get(okind)
                key = self.name(category, int(option[O.KEY_ID])) if category else None
                choice.update(option_key=key, option_pos=int(option[O.POS]))
                if okind == OptionKind.CARD_REWARD_ALT:
                    choice.update(kind="alt", alt=key)
                elif okind == OptionKind.SHOP_ENTRY:
                    choice.update(kind=SHOP_KIND.get(key or "", "shop_entry"), price=int(option[O.PRICE]))
                    if key == "RELIC":
                        choice.update(self.relic_option(frame, src, option, gains))
                    elif key in {"CHARACTER_CARD", "COLORLESS_CARD"} and int(option[O.REF_TABLE]) == int(Table.CARDS):
                        choice.update(self.card_candidate(frame, int(option[O.REF_ROW]), obs["deck_counts"]))
                        choice["kind"] = "shop_card"
                    elif key == "POTION" and int(option[O.REF_TABLE]) == int(Table.POTIONS):
                        prow = int(option[O.REF_ROW])
                        if 0 <= prow < len(potions_tab):
                            choice["potion_name"] = self.name("potion", int(potions_tab[prow, PotionCol.POTION_ID]))
                elif okind == OptionKind.TREASURE_RELIC or (
                    okind == OptionKind.EVENT_OPTION
                    and (
                        int(option[O.KEY_ID]) == self.relic_key
                        or int(option[O.REF_TABLE]) == int(Table.RELICS)
                        or src in gains
                    )
                ):
                    choice.update(kind="relic", **self.relic_option(frame, src, option, gains))
            candidates.append(choice)
        obs["candidates"] = candidates
        return obs


def _ux_guard_text(event: str | None, lang: str) -> tuple[str, str] | None:
    if not event:
        return None
    zh = lang == "zh"
    mapping = {
        "poison_lethal": (
            "UXGuard：敌方中毒伤害已必死，直接结束回合即可",
            "毒杀必死",
            "UXGuard: guaranteed poison lethal, end turn safely",
            "Poison lethal",
        ),
        "reward_relic_order": (
            "UXGuard：先领遗物再看牌，避免遗物联动漏触发",
            "先领遗物",
            "UXGuard: claim relic before card reward for relic synergies",
            "Relic first",
        ),
        "relic_before_card": (
            "UXGuard：先领遗物再看牌，避免遗物联动漏触发",
            "先领遗物",
            "UXGuard: claim relic before card reward for relic synergies",
            "Relic first",
        ),
        "pointless_potion_discard": (
            "UXGuard：拦截无意义弃药，保留当前药水",
            "保留药水",
            "UXGuard: blocked pointless potion discard",
            "Keep potion",
        ),
        "reward_reopen": (
            "UXGuard：已跳过的选牌无需重复打开",
            "防重开",
            "UXGuard: skip reopening an already-skipped card reward",
            "No reopen",
        ),
        "trial_double_down": (
            "UXGuard：拦截高风险直接弃局选项",
            "防误弃局",
            "UXGuard: blocked high-risk abandon option",
            "Safe pick",
        ),
    }
    entry = mapping.get(event)
    if entry is None:
        return None
    return (entry[0], entry[1]) if zh else (entry[2], entry[3])


def _join(parts: Sequence[str], sep: str = " · ", limit: int = 3) -> str:
    clean = []
    seen = set()
    for p in parts:
        p = p.strip()
        if p and p not in seen:
            seen.add(p)
            clean.append(p)
        if len(clean) >= limit:
            break
    return sep.join(clean)


def _cand_short_label(domain: str, cand: Mapping[str, Any], lang: str) -> str:
    zh = lang == "zh"
    if domain == "map":
        pt = cand.get("point_type") or ""
        return (POINT_TYPE_ZH if zh else POINT_TYPE_EN).get(pt, pt)
    if domain == "card_reward":
        if cand.get("kind") == "pick":
            nm = display_name("card", cand.get("card_name"), lang)
            return nm + ("+" if int(cand.get("upgrade_level", 0)) > 0 else "")
        if cand.get("alt") == "SKIP":
            return "跳过" if zh else "Skip"
        return cand.get("alt") or ("其他" if zh else "Other")
    kind = cand.get("kind", "")
    if kind in ("relic", "shop_relic"):
        return display_name("relic", cand.get("relic_name"), lang) or ("遗物" if zh else "Relic")
    if kind == "shop_card":
        nm = display_name("card", cand.get("card_name"), lang)
        return nm + ("+" if int(cand.get("upgrade_level", 0)) > 0 else "")
    if kind == "shop_removal":
        return "删牌" if zh else "Remove"
    if kind == "shop_potion":
        return display_name("potion", cand.get("potion_name"), lang) or ("药水" if zh else "Potion")
    if kind == "proceed":
        return "离店" if zh else "Leave"
    return kind


class DecisionExplainer:
    """Produces per-action human explanations and rule-vs-AI comparison metadata."""

    def __init__(self, vocab: Vocab, catalog: Catalog | None) -> None:
        self.extractor = FrameFeatureExtractor(vocab, catalog)

    def explain(
        self,
        frame: Frame,
        actions: list[dict[str, Any]],
        *,
        frame_char: str | None = None,
        lang: str = "zh",
        ux_guard_event: str | None = None,
    ) -> dict[str, Any]:
        """Enrich ``actions`` in-place with ``reason``, ``reason_short``, ``rule_top``, and return top-level metadata."""
        lang = "en" if str(lang).lower().startswith("en") else "zh"
        zh = lang == "zh"

        # Default clean fields on every action
        for item in actions:
            item["reason"] = ""
            item["reason_short"] = ""
            item["rule_top"] = False

        unbanned = [a for a in actions if not a.get("banned")]
        if not unbanned:
            return {"domain": "other", "source": "none", "rule_agrees": None, "rule_top_row": None, "summary": ""}

        ai_top = unbanned[0]
        ai_top_row = int(ai_top["row"])
        rank_of_row = {int(a["row"]): idx + 1 for idx, a in enumerate(unbanned)}

        # UXGuard deterministic override takes precedence on Top-1
        ux_msg = _ux_guard_text(ux_guard_event, lang)
        if ux_msg is not None:
            ai_top["reason"] = ux_msg[0]
            ai_top["reason_short"] = ux_msg[1]
            return {
                "domain": Kind(int(frame.gvals[G.KIND])).name.lower(),
                "source": "ux_guard",
                "rule_agrees": True,
                "rule_top_row": ai_top_row,
                "summary": ux_msg[0],
            }

        legal_rows = [int(a["row"]) for a in unbanned]
        decision = self.extractor.classify(frame, legal_rows)

        # 1. Character-specific distilled PPL-TSC rule pack (currently DEFECT)
        pack = load_character_pack(frame_char)
        if decision is not None and pack is not None and pack.character == "DEFECT":
            obs = self.extractor.build_obs(frame, decision)
            return self._explain_defect(obs, actions, unbanned, rank_of_row, pack, lang)

        # 2. Universal factual cues for non-DEFECT OOC decisions
        if decision is not None:
            obs = self.extractor.build_obs(frame, decision)
            return self._explain_generic_ooc(obs, actions, unbanned, lang)

        # 3. Rest site factual cues
        if not frame.gvals[G.IN_COMBAT] and int(frame.gvals[G.KIND]) == int(Kind.REST):
            return self._explain_rest(frame, actions, unbanned, lang)

        # 4. Combat / CardSelect / Reward / generic Event: minimal, honest confidence cue on Top-1
        return self._explain_confidence_only(frame, unbanned, lang)

    # ------------------------------------------------------------------
    # DEFECT PPL-TSC rule explanations
    # ------------------------------------------------------------------
    def _explain_defect(
        self,
        obs: dict[str, Any],
        actions: list[dict[str, Any]],
        unbanned: list[dict[str, Any]],
        rank_of_row: dict[int, int],
        pack: CharacterRulePack,
        lang: str,
    ) -> dict[str, Any]:
        zh = lang == "zh"
        domain = obs["domain"]
        evals = pack.policy.evaluate(domain, obs, pack.tiers)
        if not evals:
            return self._explain_generic_ooc(obs, actions, unbanned, lang)

        # Determine rule's ranked order
        rule_ranked = sorted(evals.keys(), key=lambda r: (-evals[r]["total"], r))
        rule_top_row = rule_ranked[0]
        ai_top_row = int(unbanned[0]["row"])
        rule_agrees = ai_top_row == rule_top_row

        # Reference competitor for AI top-1: rule_top if disagreeing, else AI #2 (if eligible)
        ai_second_row = next((int(a["row"]) for a in unbanned[1:] if int(a["row"]) in evals), None)
        ref_for_top = rule_top_row if (not rule_agrees) else ai_second_row

        by_row = {int(a["row"]): a for a in actions}
        for row, ev in evals.items():
            item = by_row.get(row)
            if item is None:
                continue
            item["rule_top"] = row == rule_top_row
            is_ai_top = row == ai_top_row
            ref_row = ref_for_top if is_ai_top else (ai_top_row if ai_top_row in evals else rule_top_row)
            ref_ev = evals.get(ref_row) if ref_row is not None and ref_row != row else None

            if domain == "map":
                reason, short = self._defect_map_reason(obs, ev, ref_ev, pack, is_ai_top, lang)
            elif domain == "card_reward":
                reason, short = self._defect_card_reason(obs, ev, evals, pack, is_ai_top, lang)
            else:
                reason, short = self._defect_relic_reason(obs, ev, ref_ev, evals, pack, is_ai_top, lang)

            # Honest disagreement tagging
            if not rule_agrees:
                if is_ai_top:
                    r_rank = rank_of_row.get(rule_top_row, 2)
                    r_lbl = _cand_short_label(domain, evals[rule_top_row]["candidate"], lang)
                    tag = (
                        f"AI与规则分歧(规则偏向#{r_rank} {r_lbl})"
                        if zh
                        else f"Differs from rules (rules prefer #{r_rank} {r_lbl})"
                    )
                    reason = _join([reason, tag], limit=4)
                    if not short:
                        short = f"AI偏向·规则#{r_rank}" if zh else f"AI pick (rule #{r_rank})"
                elif row == rule_top_row:
                    prefix = "【规则首选】" if zh else "[Rule #1] "
                    reason = prefix + reason if reason else prefix.strip()
                    short = ("规则首选·" + short if short else "规则首选") if zh else ("Rule#1·" + short if short else "Rule #1")

            item["reason"] = reason
            item["reason_short"] = short[:24] if not zh else short[:18]

        # Build concise 1-line summary banner
        ai_lbl = _cand_short_label(domain, evals[ai_top_row]["candidate"], lang) if ai_top_row in evals else ""
        r_lbl = _cand_short_label(domain, evals[rule_top_row]["candidate"], lang)
        r_rank = rank_of_row.get(rule_top_row, 2)
        if rule_agrees:
            top_short = by_row[ai_top_row]["reason_short"]
            if zh:
                summary = f"✓ 规则与AI一致 · {ai_lbl}" + (f"（{top_short}）" if top_short else "")
            else:
                summary = f"✓ Rules agree with AI · {ai_lbl}" + (f" ({top_short})" if top_short else "")
        else:
            if zh:
                summary = f"⚡ AI与规则分歧 · 规则更偏向 #{r_rank}「{r_lbl}」"
            else:
                summary = f"⚡ AI vs Rules · rules prefer #{r_rank} {r_lbl}"

        return {
            "domain": obs.get("sub_domain") or domain,
            "source": "defect_rules",
            "rule_agrees": rule_agrees,
            "rule_top_row": rule_top_row,
            "summary": summary,
        }

    def _defect_map_reason(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        is_ai_top: bool,
        lang: str,
    ) -> tuple[str, str]:
        zh = lang == "zh"
        cand = ev["candidate"]
        pt = cand.get("point_type") or ""
        rt = cand.get("route") or {}
        ref_rt = (ref_ev["candidate"].get("route") or {}) if ref_ev else {}
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))
        pots = min(2, int(obs.get("potion_count", 0)))
        base_line = float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56))
        eff_line = base_line - 0.07 * pots
        eff_pct = int(round(eff_line * 100))
        shop_gold = int(pack.tiers.get("map", {}).get("thresholds", {}).get("shop_gold", 155))
        gold = int(obs.get("gold", 0))

        n_elite = int(rt.get("n_elite", 0))
        n_rest = int(rt.get("n_rest", 0))
        rest_dist = int(rt.get("rest_dist", -1))
        shop_dist = int(rt.get("shop_dist", -1))
        fights_boss = int(rt.get("fights_to_boss", -1))
        elites_rest = int(rt.get("elites_to_rest", 0))

        reasons: list[str] = []
        shorts: list[str] = []

        # 1. Immediate node type driver
        if pt == "Elite":
            if hp_frac >= eff_line:
                if zh:
                    pot_note = f"({pots}药放宽)" if pots > 0 else ""
                    reasons.append(f"血量{hp_pct}% ≥ 精英线{eff_pct}%{pot_note}，敢打精英")
                    shorts.append(f"血{hp_pct}%·打精英")
                else:
                    reasons.append(f"HP {hp_pct}% ≥ {eff_pct}% elite line ({pots} pot)")
                    shorts.append(f"HP {hp_pct}% Elite")
            else:
                if zh:
                    reasons.append(f"血量{hp_pct}% < 精英线{eff_pct}%，硬打偏险")
                    shorts.append(f"血{hp_pct}%<红线")
                else:
                    reasons.append(f"HP {hp_pct}% < {eff_pct}% elite line (risky)")
                    shorts.append(f"HP {hp_pct}%<{eff_pct}% risky")
        elif pt == "RestSite":
            if hp_frac < 0.70:
                reasons.append(f"血量{hp_pct}%偏低，直达火堆回血/稳血" if zh else f"Low HP ({hp_pct}%), reach Rest now")
                shorts.append("低血直达火堆" if zh else "Low HP Rest")
            else:
                reasons.append(f"血量{hp_pct}%健康，进火堆可升级核心牌" if zh else f"Healthy ({hp_pct}%), free Smith")
                shorts.append("进火堆升级" if zh else "Rest/Smith")
        elif pt == "Shop":
            if gold >= shop_gold:
                reasons.append(f"手握{gold}金(≥{shop_gold})，进商店变现" if zh else f"{gold}g (≥{shop_gold}), good shop value")
                shorts.append(f"{gold}金进商店" if zh else f"{gold}g Shop")
            else:
                reasons.append(f"仅{gold}金(<{shop_gold})，进店购买力偏弱" if zh else f"Only {gold}g (<{shop_gold}), weak shop")
                shorts.append(f"仅{gold}金偏穷" if zh else f"Low gold {gold}g")
        elif pt == "Monster":
            if obs["act_index"] == 0 and obs["act_floor"] <= 5:
                reasons.append("第1幕前5层小怪消耗大、规则扣分多" if zh else "Act 1 early combat penalized")
                shorts.append("前5层慎打小怪" if zh else "Early fight -")
            elif hp_frac < 0.60:
                reasons.append(f"血量{hp_pct}%偏低，普通战易掉血" if zh else f"Low HP ({hp_pct}%), combat drains HP")
        elif pt == "Unknown":
            if hp_frac < 0.60:
                reasons.append("问号不确定性高，低血时规则更保守" if zh else "Unknown room risky at low HP")
                shorts.append("低血慎走问号" if zh else "Risky ?")
            else:
                reasons.append("问号收益波动大，不如高价值房稳定" if zh else "High variance ? room")

        # 2. Look-ahead route drivers (elites, rest distance, fights to boss, nearby shop)
        ref_elites = int(ref_rt.get("n_elite", -1))
        if n_elite > 0:
            if ref_elites >= 0 and n_elite > ref_elites and hp_frac >= 0.45:
                diff = n_elite - ref_elites
                reasons.append(f"此线可达{n_elite}精英(多{diff}个发育机会)" if zh else f"{n_elite} elites ahead (+{diff})")
                if not shorts:
                    shorts.append(f"多{diff}精英·共{n_elite}")
            elif pt != "Elite" and hp_frac >= 0.50:
                reasons.append(f"后续可达{n_elite}精英/{n_rest}火堆" if zh else f"{n_elite} elites / {n_rest} rests ahead")
                if not shorts:
                    shorts.append(f"可达{n_elite}精英" if zh else f"{n_elite} Elites")
            elif ref_elites >= 0 and n_elite < ref_elites and hp_frac >= 0.56:
                reasons.append(f"后续仅{n_elite}精英(比对比线少{ref_elites - n_elite}个)" if zh else f"Only {n_elite} elites ahead")

        if pt != "RestSite" and rest_dist >= 0 and hp_frac < 0.65:
            ref_rd = int(ref_rt.get("rest_dist", -1))
            if rest_dist <= 2 or (ref_rd >= 0 and rest_dist < ref_rd):
                reasons.append(f"血量{hp_pct}%，{rest_dist}步内可达火堆" if zh else f"Rest in {rest_dist} steps")
                if not shorts:
                    shorts.append(f"{rest_dist}步到火堆" if zh else f"Rest in {rest_dist}")

        ref_fb = int(ref_rt.get("fights_to_boss", -1))
        if fights_boss >= 0 and hp_frac < 0.80:
            if ref_fb >= 0 and fights_boss < ref_fb:
                reasons.append(f"到Boss仅{fights_boss}战(少{ref_fb - fights_boss}战省血)" if zh else f"Only {fights_boss} fights to Boss")
                if not shorts:
                    shorts.append(f"少战省血({fights_boss}战)" if zh else f"{fights_boss} fights")
            elif ref_fb >= 0 and fights_boss > ref_fb and hp_frac < 0.65:
                reasons.append(f"到Boss需{fights_boss}战，血线压力更大" if zh else f"{fights_boss} fights to Boss (taxing)")

        if pt != "Shop" and shop_dist in (0, 1, 2) and gold >= shop_gold:
            reasons.append(f"手握{gold}金，{shop_dist}步内有商店" if zh else f"{gold}g, Shop in {shop_dist}")
            if not shorts:
                shorts.append(f"{gold}金·近商店" if zh else f"Shop in {shop_dist}")

        if hp_frac < 0.55 and elites_rest > 0 and rest_dist > 0:
            reasons.append(f"到火堆前还要顶{elites_rest}个精英" if zh else f"{elites_rest} elite(s) before Rest")

        if not reasons:
            if zh:
                reasons.append(f"此线可达{n_elite}精英/{n_rest}火堆" if rt else f"当前血量{hp_pct}%")
            else:
                reasons.append(f"{n_elite} elites / {n_rest} rests ahead" if rt else f"HP {hp_pct}%")
        if not shorts:
            shorts.append(f"{n_elite}精英/{n_rest}火堆" if zh else f"{n_elite}E/{n_rest}R")

        return _join(reasons, limit=2), shorts[0]

    def _defect_card_reason(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        evals: Mapping[int, dict[str, Any]],
        pack: CharacterRulePack,
        is_ai_top: bool,
        lang: str,
    ) -> tuple[str, str]:
        zh = lang == "zh"
        cand = ev["candidate"]
        act_idx = int(obs["act_index"])
        act_num = act_idx + 1
        deck_size = int(obs["deck_size"])
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))

        # SKIP / alternative option
        if cand.get("kind") == "alt":
            if cand.get("alt") == "SKIP":
                reasons: list[str] = []
                shorts: list[str] = []
                best_grade = self._best_offered_card_grade(evals, pack, act_idx)
                want_skip = is_ai_top or (ev["total"] >= max(v["total"] for v in evals.values()) - 1e-9)
                if act_idx == 0 and int(obs["act_floor"]) >= 4 and deck_size > 11:
                    reasons.append(
                        f"第1幕第{obs['act_floor']}层牌组已{deck_size}张(>11)，慎拿普通牌"
                        if zh
                        else f"Act 1 F{obs['act_floor']} deck {deck_size} (>11): selective skips"
                    )
                    if want_skip:
                        shorts.append(f"牌厚{deck_size}张·宜跳过" if zh else f"Deck {deck_size}·Skip")
                elif deck_size >= 18:
                    reasons.append(
                        f"牌组已{deck_size}张(≥18门槛)，避免稀释抽牌"
                        if zh
                        else f"Deck {deck_size} (≥18): avoid bloating draws"
                    )
                    if want_skip:
                        shorts.append(f"牌厚{deck_size}张·宜跳过" if zh else f"Deck {deck_size}·Skip")
                if best_grade in ("C", "D"):
                    reasons.append(f"候选最高仅{best_grade}级，不值得拿" if zh else f"Best offer is only {best_grade}-tier")
                    if not shorts:
                        shorts.append(f"仅{best_grade}级·宜跳过" if zh else f"Max {best_grade}·Skip")
                elif best_grade in ("S", "A") and not want_skip:
                    reasons.append(f"候选含{best_grade}级强牌，通常不跳过" if zh else f"{best_grade}-tier offer available")
                    if not shorts:
                        shorts.append(f"有{best_grade}级牌" if zh else f"{best_grade}-tier up")
                if not reasons:
                    reasons.append(f"当前牌组{deck_size}张，候选收益不足以进牌库" if zh else f"Deck {deck_size}, offers below bar")
                if not shorts:
                    shorts.append("候选偏弱·跳过" if want_skip else f"牌组{deck_size}张") if zh else shorts.append("Skip" if want_skip else f"Deck {deck_size}")
                return _join(reasons, limit=2), shorts[0]
            return (cand.get("alt") or ""), ""

        # Card pick
        card_name = cand.get("card_name")
        grade = pack.grade("card_reward", act_idx, card_name)
        contribs = ev["contribs"]
        reasons = []
        shorts = []

        if grade:
            if zh:
                g_desc = {"S": "核心强卡", "A": "优质好卡", "B": "可用中坚", "C": "偏弱", "D": "低梯队"}.get(grade, "")
                reasons.append(f"第{act_num}幕 {grade}级({g_desc})" if g_desc else f"第{act_num}幕 {grade}级")
                shorts.append(f"第{act_num}幕{grade}级")
            else:
                reasons.append(f"Act {act_num} {grade}-tier")
                shorts.append(f"A{act_num} {grade}-tier")

        # Rank non-trivial rule terms by absolute weighted magnitude
        frost_cnt = defect_policy.count_group(obs, defect_policy.FROST)
        focus_cnt = defect_policy.count_group(obs, defect_policy.FOCUS)
        tempo_cnt = defect_policy.count_group(obs, defect_policy.EARLY_TEMPO)
        makers_cnt = defect_policy.count_group(obs, defect_policy.STATUS_MAKERS)
        copies = int(cand.get("copies_in_deck", 0))
        cost2_pct = int(round(100 * int(obs.get("cost2plus_count", 0)) / max(1, deck_size)))

        term_notes: list[tuple[float, str, str]] = []
        for tname, val in contribs.items():
            if abs(val) < 0.18:
                continue
            if tname == "upgraded" and val > 0:
                term_notes.append((abs(val), "已升级省火堆" if zh else "Pre-upgraded", "已升级" if zh else "Upgraded"))
            elif tname == "duplicates" and val < 0:
                term_notes.append((abs(val), f"牌组已有{copies}张(递减)" if zh else f"{copies}x already in deck", f"已有{copies}张" if zh else f"{copies}x dup"))
            elif tname == "frost_gap" and val > 0:
                term_notes.append((abs(val), f"缺冰球组件({frost_cnt}/4)" if zh else f"Need Frost ({frost_cnt}/4)", "缺冰球" if zh else "Need Frost"))
            elif tname == "focus_engine" and val > 0:
                term_notes.append((abs(val), f"已有{frost_cnt}张冰球，补集中力" if zh else f"{frost_cnt} Frost: scale Focus", "配冰补集中" if zh else "Focus+Frost"))
            elif tname == "orb_engine" and val > 0:
                term_notes.append((abs(val), f"球系已成型({frost_cnt + focus_cnt}张)，收益放大" if zh else f"Orb engine ({frost_cnt + focus_cnt}), strong payoff", "球系联动" if zh else "Orb payoff"))
            elif tname == "frost_payoff" and val > 0:
                term_notes.append((abs(val), f"已有{frost_cnt}张冰球，冰矛联动" if zh else f"Synergy with {frost_cnt} Frost", "冰球联动" if zh else "Frost payoff"))
            elif tname == "damage_gap" and val > 0:
                term_notes.append((abs(val), f"第1幕补节奏({tempo_cnt}/4)" if zh else f"Act 1 tempo ({tempo_cnt}/4)", "补前期节奏" if zh else "A1 tempo"))
            elif tname == "block_gap" and val > 0:
                term_notes.append((abs(val), f"血量{hp_pct}%偏低，补即时格挡" if zh else f"HP {hp_pct}%, adds Block", "低血补格挡" if zh else "Adds Block"))
            elif tname == "draw_gap" and val > 0:
                term_notes.append((abs(val), "牌组缺过牌，提升运转" if zh else "Low draw density", "补过牌" if zh else "Adds Draw"))
            elif tname == "costly_curve":
                if val > 0:
                    term_notes.append((abs(val), f"高费占比{cost2_pct}%，补产费解卡手" if zh else f"{cost2_pct}% high-cost: adds Energy", "补产费" if zh else "Adds Energy"))
                else:
                    term_notes.append((abs(val), f"高费占比{cost2_pct}%偏高，再拿易卡手" if zh else f"{cost2_pct}% high-cost: clunky", "高费易卡手" if zh else "Clunky cost"))
            elif tname == "status_engine" and val > 0:
                aeonglass = "AEONGLASS_BOSS" in (obs.get("boss_name"), obs.get("second_boss_name"))
                if aeonglass:
                    term_notes.append((abs(val), "关底永世沙漏，状态收益牌大涨" if zh else "Aeonglass Boss: status payoff", "克永世沙漏" if zh else "Vs Aeonglass"))
                elif makers_cnt > 0:
                    term_notes.append((abs(val), f"牌组有{makers_cnt}张造状态牌，触发联动" if zh else f"{makers_cnt} status makers synergy", "状态联动" if zh else "Status syn"))

        term_notes.sort(key=lambda x: -x[0])
        for _, full_t, short_t in term_notes[:2]:
            reasons.append(full_t)
            if len(shorts) < 2:
                shorts.append(short_t)

        if not reasons:
            reasons.append(f"第{act_num}幕未见高分拟合，按基础判断" if zh else f"Unranked in Act {act_num}")
        short_str = "·".join(shorts[:2]) if shorts else (f"第{act_num}幕" if zh else f"Act {act_num}")
        return _join(reasons, limit=3), short_str

    def _defect_relic_reason(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        evals: Mapping[int, dict[str, Any]],
        pack: CharacterRulePack,
        is_ai_top: bool,
        lang: str,
    ) -> tuple[str, str]:
        zh = lang == "zh"
        cand = ev["candidate"]
        sub = obs.get("sub_domain") or "ancient_event"
        act_idx = int(obs["act_index"])
        act_num = act_idx + 1
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))
        deck_size = int(obs["deck_size"])
        gold = int(obs.get("gold", 0))
        kind = cand.get("kind", "")
        reasons: list[str] = []
        shorts: list[str] = []

        # Ancient event / Treasure relic
        if sub != "shop_relic":
            rname = cand.get("relic_name")
            grade = pack.grade("ancient_event", act_idx, rname)
            if grade:
                reasons.append(f"第{act_num}幕先古 {grade}级赠礼" if zh else f"Act {act_num} {grade}-tier gift")
                shorts.append(f"先古{grade}级" if zh else f"Gift {grade}")
            if ev["contribs"].get("ancient_health", 0.0) > 0.25:
                reasons.append(f"血量{hp_pct}%偏低，回复/血上限礼加分" if zh else f"Low HP ({hp_pct}%), recovery gift")
                shorts.append("低血回复礼" if zh else "Recovery")
            if ev["contribs"].get("ancient_tempo", 0.0) > 0.25:
                reasons.append(f"牌组仅{deck_size}张，前期即战力收益高" if zh else f"Thin deck ({deck_size}), strong tempo")
                shorts.append("薄牌即战力" if zh else "Tempo")
            if ref_ev is not None and (ev["beta"] - ref_ev["beta"]) >= 1.8:
                reasons.append("基础强度明显领先次选" if zh else "Clearly stronger base value")
            if not reasons:
                reasons.append(f"第{act_num}幕先古/遗物综合排序靠前" if is_ai_top else f"第{act_num}幕先古/遗物次选") if zh else reasons.append("Relic comparison")
            return _join(reasons, limit=2), "·".join(shorts[:2])

        # Shop actions
        price = int(cand.get("price", 0))
        if kind == "shop_relic":
            rname = cand.get("relic_name")
            grade = pack.grade("shop_relic", act_idx, rname)
            if grade:
                reasons.append(f"第{act_num}幕商店 {grade}级遗物" if zh else f"Act {act_num} {grade}-tier shop relic")
                shorts.append(f"商店{grade}级" if zh else f"Shop {grade}")
            if rname in defect_policy.ORB_RELICS_EXPLAIN:
                reasons.append("球系核心遗物(强化充能球)" if zh else "Core orb-synergy relic")
                shorts.append("球系核心" if zh else "Orb relic")
            if ev["contribs"].get("shop_defense", 0.0) > 0.25:
                reasons.append(f"血量{hp_pct}%偏低，防猝死/减伤遗物" if zh else f"Low HP ({hp_pct}%), defensive relic")
                shorts.append("保命遗物" if zh else "Defense")
            if price > 0:
                p_note = f"{price}金偏贵" if (zh and price >= 240) else (f"售价{price}金" if zh else f"{price}g")
                reasons.append(p_note)
                if len(shorts) < 2:
                    shorts.append(f"{price}金" if zh else f"{price}g")
        elif kind == "shop_removal":
            curses = int(obs.get("curse_status_count", 0))
            basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
            if curses > 0:
                reasons.append(f"含{curses}张诅咒/状态 + {basics}基础牌，{price}金删牌划算" if zh else f"Remove curse ({curses}) + {basics} basics for {price}g")
                shorts.append(f"删诅咒·{price}金" if zh else f"Purge {price}g")
            else:
                reasons.append(f"精简{basics}张基础牌(打击/防御)，删牌价{price}金" if zh else f"Trim {basics} basics for {price}g")
                shorts.append(f"删基础·{price}金" if zh else f"Trim {price}g")
        elif kind == "shop_card":
            cname = cand.get("card_name")
            grade = pack.grade("card_reward", act_idx, cname)
            copies = int(cand.get("copies_in_deck", 0))
            if grade:
                reasons.append(f"第{act_num}幕 {grade}级卡" if zh else f"Act {act_num} {grade}-tier card")
                shorts.append(f"{grade}级卡" if zh else f"{grade}-card")
            if int(cand.get("upgrade_level", 0)) > 0:
                reasons.append("已升级" if zh else "Upgraded")
            if price > 0:
                reasons.append(f"售价{price}金" if zh else f"{price}g")
                if len(shorts) < 2:
                    shorts.append(f"{price}金" if zh else f"{price}g")
            if copies > 0:
                reasons.append(f"牌组已有{copies}张" if zh else f"{copies}x in deck")
            elif deck_size > 22:
                reasons.append(f"牌组已{deck_size}张偏厚" if zh else f"Thick deck ({deck_size})")
        elif kind == "shop_potion":
            if hp_frac < 0.70 and int(obs.get("potion_count", 0)) < int(obs.get("potion_slots", 0)):
                reasons.append(f"血量{hp_pct}%偏低且有药槽，买救急药({price}金)" if zh else f"Low HP ({hp_pct}%), buy emergency potion ({price}g)")
                shorts.append(f"救急药·{price}金" if zh else f"Potion {price}g")
            else:
                reasons.append(f"当前血量{hp_pct}%，{price}金买药非必需" if zh else f"HP {hp_pct}%, potion optional ({price}g)")
                shorts.append(f"药水·{price}金" if zh else f"Pot {price}g")
        elif kind == "proceed":
            reasons.append(f"货架性价比不足，留{gold}金等后续" if zh else f"Save {gold}g for later")
            shorts.append(f"留{gold}金离店" if zh else f"Save {gold}g")

        return _join(reasons, limit=3), "·".join(shorts[:2])

    @staticmethod
    def _best_offered_card_grade(
        evals: Mapping[int, dict[str, Any]],
        pack: CharacterRulePack,
        act_idx: int,
    ) -> str | None:
        order = {"S": 0, "A": 1, "B": 2, "C": 3, "D": 4}
        best: str | None = None
        for ev in evals.values():
            c = ev["candidate"]
            if c.get("kind") == "pick":
                g = pack.grade("card_reward", act_idx, c.get("card_name"))
                if g and (best is None or order[g] < order[best]):
                    best = g
        return best

    # ------------------------------------------------------------------
    # Universal factual cues (non-DEFECT OOC, Rest, Combat)
    # ------------------------------------------------------------------
    def _explain_generic_ooc(
        self,
        obs: Mapping[str, Any],
        actions: list[dict[str, Any]],
        unbanned: list[dict[str, Any]],
        lang: str,
    ) -> dict[str, Any]:
        zh = lang == "zh"
        domain = obs["domain"]
        by_row = {int(a["row"]): a for a in actions}
        hp_pct = int(round(float(obs.get("hp_frac") or 0.0) * 100))
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))

        for cand in obs.get("candidates", ()):
            row = int(cand["action_idx"])
            item = by_row.get(row)
            if item is None or item.get("banned"):
                continue
            parts: list[str] = []
            short = ""
            if domain == "map":
                rt = cand.get("route") or {}
                ne, nr = int(rt.get("n_elite", 0)), int(rt.get("n_rest", 0))
                rd, sd = int(rt.get("rest_dist", -1)), int(rt.get("shop_dist", -1))
                if rt:
                    parts.append(f"可达{ne}精英/{nr}火堆" if zh else f"{ne} elites / {nr} rests")
                    if rd >= 0 and hp_pct < 65:
                        parts.append(f"{rd}步到火堆" if zh else f"Rest in {rd}")
                    if sd in (0, 1, 2) and gold >= 150:
                        parts.append(f"{gold}金·{sd}步商店" if zh else f"{gold}g · Shop in {sd}")
                    short = f"{ne}精英/{nr}火堆" if zh else f"{ne}E/{nr}R"
            elif domain == "card_reward":
                if cand.get("kind") == "pick":
                    if int(cand.get("upgrade_level", 0)) > 0:
                        parts.append("已升级" if zh else "Upgraded")
                    copies = int(cand.get("copies_in_deck", 0))
                    if copies > 0:
                        parts.append(f"牌组已有{copies}张" if zh else f"{copies}x in deck")
                    parts.append(f"当前牌组{deck_size}张" if zh else f"Deck {deck_size}")
                    short = "已升级" if int(cand.get("upgrade_level", 0)) > 0 else (f"已有{copies}张" if copies > 0 else "")
                elif cand.get("alt") == "SKIP":
                    parts.append(f"当前牌组{deck_size}张，保留抽牌质量" if zh else f"Deck {deck_size}, keep deck lean")
                    short = f"牌组{deck_size}张" if zh else f"Deck {deck_size}"
            elif obs.get("sub_domain") == "shop_relic":
                price = int(cand.get("price", 0))
                if cand.get("kind") == "proceed":
                    parts.append(f"保留{gold}金" if zh else f"Keep {gold}g")
                    short = f"留{gold}金" if zh else f"Save {gold}g"
                elif price > 0:
                    parts.append(f"售价{price}金(余{max(0, gold - price)}金)" if zh else f"{price}g ({max(0, gold - price)}g left)")
                    short = f"{price}金" if zh else f"{price}g"
            item["reason"] = _join(parts, limit=2)
            item["reason_short"] = short

        # Add AI confidence hint on Top-1 if no character rule pack yet
        conf = self._confidence_note(unbanned, lang)
        if conf:
            top = unbanned[0]
            top["reason"] = _join([top["reason"], conf[0]], limit=3)
            if not top["reason_short"]:
                top["reason_short"] = conf[1]

        return {
            "domain": obs.get("sub_domain") or domain,
            "source": "generic",
            "rule_agrees": None,
            "rule_top_row": None,
            "summary": ("通用局面信息（当前角色专属规则包待蒸馏）" if zh else "Objective cues (character rule pack pending)"),
        }

    def _explain_rest(
        self,
        frame: Frame,
        actions: list[dict[str, Any]],
        unbanned: list[dict[str, Any]],
        lang: str,
    ) -> dict[str, Any]:
        zh = lang == "zh"
        st = self.extractor.state(frame)
        dk = self.extractor.deck(frame)
        hp_pct = int(round(float(st.get("hp_frac") or 0.0) * 100))
        unupg = max(0, int(st["deck_size"]) - int(dk["upgraded_count"]) - int(dk["curse_status_count"]))
        options = frame.table(Table.OPTIONS)
        by_row = {int(a["row"]): a for a in actions}
        for a in unbanned:
            row = int(a["row"])
            act = frame.actions[row]
            if int(act[A.VERB]) == int(Verb.CHOOSE_OPTION) and int(act[A.SRC_TABLE]) == int(Table.OPTIONS):
                src = int(act[A.SRC_ROW])
                if 0 <= src < len(options):
                    key = self.extractor.name("rest_option", int(options[src, O.KEY_ID])) or ""
                    if "HEAL" in key or "REST" in key:
                        if hp_pct < 55:
                            by_row[row]["reason"] = f"血量仅{st['hp']}/{st['max_hp']}({hp_pct}%)，血线偏低宜回复" if zh else f"Low HP {st['hp']}/{st['max_hp']} ({hp_pct}%)"
                            by_row[row]["reason_short"] = f"低血{hp_pct}%回复" if zh else f"Heal ({hp_pct}%)"
                        else:
                            by_row[row]["reason"] = f"当前血量{st['hp']}/{st['max_hp']}({hp_pct}%)" if zh else f"HP {st['hp']}/{st['max_hp']} ({hp_pct}%)"
                    elif "SMITH" in key or "UPGRADE" in key:
                        by_row[row]["reason"] = f"血量{hp_pct}% · 牌组约{unupg}张未升级" if zh else f"HP {hp_pct}% · ~{unupg} unupgraded"
                        by_row[row]["reason_short"] = f"血{hp_pct}%·升级" if zh else "Smith"
        conf = self._confidence_note(unbanned, lang)
        if conf:
            unbanned[0]["reason"] = _join([unbanned[0]["reason"], conf[0]], limit=2)
        return {"domain": "rest", "source": "generic", "rule_agrees": None, "rule_top_row": None, "summary": ""}

    def _explain_confidence_only(
        self,
        frame: Frame,
        unbanned: list[dict[str, Any]],
        lang: str,
    ) -> dict[str, Any]:
        conf = self._confidence_note(unbanned, lang)
        if conf:
            unbanned[0]["reason"] = conf[0]
            # Keep combat hand highlights uncluttered; don't populate reason_short in combat
            if not frame.gvals[G.IN_COMBAT]:
                unbanned[0]["reason_short"] = conf[1]
        return {
            "domain": Kind(int(frame.gvals[G.KIND])).name.lower(),
            "source": "confidence",
            "rule_agrees": None,
            "rule_top_row": None,
            "summary": "",
        }

    @staticmethod
    def _confidence_note(unbanned: list[dict[str, Any]], lang: str) -> tuple[str, str] | None:
        if len(unbanned) < 2:
            return None
        zh = lang == "zh"
        p1 = float(unbanned[0].get("prob", 0.0))
        p2 = float(unbanned[1].get("prob", 0.0))
        d2 = abs(float(unbanned[1].get("delta_logit", 0.0)))
        if p1 >= 0.88 and d2 >= 2.2:
            return ("AI 高度确信（明显领先次选）", "高确信") if zh else ("High AI confidence (clear lead)", "Clear best")
        if (p1 - p2) <= 0.12 or d2 <= 0.45:
            return ("与 #2 差距很小，可按打法自选", "与#2接近") if zh else ("Close to #2, player preference", "Close call")
        return None
