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

from rules import CharacterRulePack, character_policies, defect_policy, display_name, load_character_pack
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
        cost2plus_cards: Counter[str] = Counter()
        curse_status_cards: Counter[str] = Counter()
        cost_sum = 0
        actor = int(frame.gvals[G.ACTING_SEAT])
        for row in frame.table(Table.CARDS):
            if int(row[C.ZONE]) != int(Zone.DECK) or int(row[C.SEAT]) != actor:
                continue
            card_id, level, n = int(row[C.CARD_ID]), int(row[C.UPGRADE_LEVEL]), int(row[C.COUNT])
            name = self.name("card", card_id)
            key = name or "<UNK>"
            counts[key] += n
            entry = self.catalog_entry("card", card_id, level)
            ctype = entry.get("type")
            types[ctype] += n
            if ctype in ("Curse", "Status") and name:
                curse_status_cards[name] += n
            cost = int(row[C.ENERGY_COST])
            if cost >= 0 and not entry.get("costs_x"):
                stats["fixed_cost_count"] += n
                if cost == 0:
                    stats["cost0_count"] += n
                if cost >= 2:
                    stats["cost2plus_count"] += n
                    if name:
                        cost2plus_cards[name] += n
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
            cost2plus_cards=dict(cost2plus_cards),
            curse_status_cards=dict(curse_status_cards),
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
            u, v = int(e[MapEdgeCol.FROM_NODE_ROW]), int(e[MapEdgeCol.TO_NODE_ROW])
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

    def _compute_single_path_max(self, frame: Frame) -> dict[int, dict[str, int]]:
        """DAG DP for true single-path maximum elites and campfires reachable from each map node.

        Unlike Table.ROUTE's n_elite/n_rest (which sums all distinct nodes across the entire
        reachable subgraph), this returns the maximum a player can actually visit on ONE path.
        """
        nodes = frame.table(Table.MAP_NODES)
        edges = frame.table(Table.MAP_EDGES)
        n_nodes = len(nodes)
        if n_nodes == 0 or len(edges) == 0:
            return {}
        adj: list[list[int]] = [[] for _ in range(n_nodes)]
        for e in edges:
            u, v = int(e[MapEdgeCol.FROM_NODE_ROW]), int(e[MapEdgeCol.TO_NODE_ROW])
            if 0 <= u < n_nodes and 0 <= v < n_nodes and int(nodes[v, M.ROW]) > int(nodes[u, M.ROW]):
                adj[u].append(v)
        pt_elite = self.pt_ids["elite"]
        pt_rest = self.pt_ids["rest"]
        order = sorted(range(n_nodes), key=lambda u: int(nodes[u, M.ROW]))
        max_e: dict[int, int] = {}
        max_r: dict[int, int] = {}
        for u in reversed(order):
            pt = int(nodes[u, M.POINT_TYPE])
            is_e = 1 if pt == pt_elite else 0
            is_r = 1 if pt == pt_rest else 0
            outs = adj[u]
            if not outs:
                max_e[u] = is_e
                max_r[u] = is_r
            else:
                max_e[u] = is_e + max(max_e[v] for v in outs)
                max_r[u] = is_r + max(max_r[v] for v in outs)
        return {u: {"elites": max_e[u], "rests": max_r[u]} for u in range(n_nodes)}

    def map_routes(self, frame: Frame) -> dict[int, dict[str, int]]:
        routes = frame.route
        if routes is not None and len(routes) > 0:
            return {
                int(r[0]): {col.name.lower(): int(r[col]) for col in RouteCol}
                for r in routes
            }
        return self._compute_route_fallback(frame)

    def map_candidate(
        self,
        frame: Frame,
        src: int,
        routes: Mapping[int, dict[str, int]],
        path_max: Mapping[int, dict[str, int]] | None = None,
    ) -> dict[str, Any]:
        nodes = frame.table(Table.MAP_NODES)
        if not (0 <= src < len(nodes)):
            return dict(kind="travel", row=-1, col=-1, point_type=None, route=routes.get(src), path_max=None)
        node = nodes[src]
        return dict(
            kind="travel",
            row=int(node[M.ROW]),
            col=int(node[M.COL]),
            point_type=self.name("enum:MapPointType", int(node[M.POINT_TYPE])),
            route=routes.get(src),
            path_max=(path_max or {}).get(src),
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
        path_max: dict[int, dict[str, int]] = {}
        if domain == "map":
            routes = self.map_routes(frame)
            path_max = self._compute_single_path_max(frame)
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
                choice.update(self.map_candidate(frame, src, routes, path_max))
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


def _dots(count: int, target: int) -> str:
    filled = max(0, min(int(count), int(target)))
    empty = max(0, int(target) - filled)
    return "●" * filled + "○" * empty


def _q(name: str, zh: bool) -> str:
    return f"「{name}」" if zh else f'"{name}"'


def _format_card_counter(counts: Mapping[str, int], lang: str, limit: int = 2) -> tuple[str, int]:
    """Return ``(formatted_card_names, total_count)`` for a card-id -> count mapping."""
    zh = lang == "zh"
    items = [(k, int(v)) for k, v in counts.items() if k and k != "<UNK>" and int(v) > 0]
    if not items:
        return ("", 0)
    total = sum(v for _, v in items)
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    shown = [_q(display_name("card", k, lang), zh) for k, _ in items[:limit]]
    if zh:
        joined = "".join(shown)
        if len(items) > limit:
            joined += f"等{total}张"
    else:
        joined = ", ".join(shown)
        if len(items) > limit:
            joined += f" (+{total - sum(v for _, v in items[:limit])} more)"
    return (joined, total)


def _deck_group_names(obs: Mapping[str, Any], group: frozenset[str], lang: str, limit: int = 2) -> tuple[str, int]:
    deck = obs.get("deck_counts") or {}
    subset = {k: int(v) for k, v in deck.items() if k in group and int(v) > 0}
    return _format_card_counter(subset, lang, limit=limit)


def _boss_display(obs: Mapping[str, Any], lang: str) -> str:
    names: list[str] = []
    for key in ("boss_name", "second_boss_name"):
        raw = obs.get(key)
        if raw:
            nm = display_name("encounter", raw, lang)
            if nm and nm not in names:
                names.append(nm)
    return " / ".join(names)


def _strength_badge(diff: float, lang: str) -> str:
    zh = lang == "zh"
    mag = abs(diff)
    if diff >= 0:
        if mag >= 2.2:
            return "极强" if zh else "Major +"
        if mag >= 1.1:
            return "强" if zh else "Strong +"
        if mag >= 0.5:
            return "中强" if zh else "Medium +"
        return "加分" if zh else "Slight +"
    if mag >= 2.2:
        return "大扣分" if zh else "Major -"
    if mag >= 1.1:
        return "明显扣分" if zh else "Strong -"
    if mag >= 0.5:
        return "扣分" if zh else "Minus"
    return "略扣分" if zh else "Slight -"


def _relic_strength_text(
    pack: CharacterRulePack,
    domain_key: str,
    act_index: int,
    relic_name: str | None,
    lang: str,
) -> tuple[str, str, str]:
    """Plain-language relic value phrasing (no S/A/B/C/D jargon)."""
    zh = lang == "zh"
    grade = pack.grade(domain_key, act_index, relic_name)
    if not grade:
        return ("", "", "")
    pct = pack.top_percentile(domain_key, act_index, relic_name)
    act_num = min(2, max(0, int(act_index))) + 1
    pct_zh = f"第{act_num}幕排前{pct}%" if pct is not None and pct <= 50 else (f"第{act_num}幕排后{100 - pct}%" if pct is not None else "")
    pct_en = f"top {pct}% in Act {act_num}" if pct is not None and pct <= 50 else (f"bottom {100 - pct}% in Act {act_num}" if pct is not None else "")
    is_shop = domain_key == "shop_relic"
    kind_zh = "商店遗物" if is_shop else "先古遗物"
    kind_en = "shop relic" if is_shop else "ancient gift"
    if grade == "S":
        return (
            (f"第{act_num}幕顶尖{kind_zh}", "顶尖遗物" if is_shop else "顶尖先古礼", f"第{act_num}幕最顶尖的{kind_zh}（{pct_zh}）")
            if zh
            else (f"Top-tier {kind_en}", "Top relic", f"Top-priority {kind_en} ({pct_en})")
        )
    if grade == "A":
        return (
            (f"第{act_num}幕强力{kind_zh}", "强力遗物" if is_shop else "强力先古礼", f"第{act_num}幕表现很稳的强力{kind_zh}（{pct_zh}）")
            if zh
            else (f"Strong {kind_en}", "Strong", f"High-value {kind_en} ({pct_en})")
        )
    if grade == "B":
        return (
            (f"第{act_num}幕中规中矩的{kind_zh}", "常规可用", f"第{act_num}幕表现中等的{kind_zh}（{pct_zh}）")
            if zh
            else (f"Solid {kind_en}", "Playable", f"Mid-tier {kind_en} ({pct_en})")
        )
    if grade == "C":
        return (
            (f"第{act_num}幕偏弱的{kind_zh}", "性价比偏低", f"第{act_num}幕表现偏弱的{kind_zh}")
            if zh
            else (f"Below-average {kind_en}", "Weak", f"Below-bar {kind_en}")
        )
    return (
        (f"第{act_num}幕很少选的{kind_zh}", "很少选", f"在高胜率打法里很少选的{kind_zh}")
        if zh
        else (f"Low-priority {kind_en}", "Low prio", f"Rarely taken {kind_en}")
    )


def _path_counts(cand: Mapping[str, Any] | None) -> tuple[int | None, int | None]:
    """Return true single-path maximum (elites, rests) for display, never subgraph totals."""
    if not cand:
        return None, None
    pm = cand.get("path_max")
    if isinstance(pm, Mapping) and "elites" in pm and "rests" in pm:
        return int(pm["elites"]), int(pm["rests"])
    return None, None


class DecisionExplainer:
    """Produces per-action human explanations, premise dashboards, and Thinking Card breakdowns."""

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
        """Enrich ``actions`` in-place with ``reason``, ``reason_short``, ``rule_top``, ``detail``."""
        lang = "en" if str(lang).lower().startswith("en") else "zh"

        for item in actions:
            item["reason"] = ""
            item["reason_short"] = ""
            item["rule_top"] = False
            item["detail"] = None

        unbanned = [a for a in actions if not a.get("banned")]
        if not unbanned:
            return {
                "domain": "other",
                "source": "none",
                "rule_agrees": None,
                "rule_top_row": None,
                "premise": "",
                "summary": "",
            }

        ai_top = unbanned[0]
        ai_top_row = int(ai_top["row"])
        rank_of_row = {int(a["row"]): idx + 1 for idx, a in enumerate(unbanned)}

        ux_msg = _ux_guard_text(ux_guard_event, lang)
        if ux_msg is not None:
            zh = lang == "zh"
            ai_top["reason"] = ux_msg[0]
            ai_top["reason_short"] = ux_msg[1]
            ai_top["detail"] = {
                "title": ("安全护栏触发（确定性规则）" if zh else "UXGuard Deterministic Rule"),
                "verdict": ux_msg[0],
                "verdict_tone": "agree",
                "premise": (
                    "此步属于无条件最优或防误操作的安全护栏（例如敌方中毒必死、先领遗物防漏触发联动），直接优先于神经网络输出。"
                    if zh
                    else "A deterministic safety/ordering guard triggered (e.g. guaranteed poison lethal or claiming relic before cards)."
                ),
                "compare_label": ("触发条件" if zh else "Guard trigger"),
                "factors": [{"label": ux_msg[0], "impact": 1.0, "strength": ("确定" if zh else "Forced"), "positive": True}],
                "counter": (
                    "通常无需反着选；仅当你有特殊娱乐测试目的时才手动跳过。"
                    if zh
                    else "Almost never worth overriding unless intentionally testing an edge case."
                ),
            }
            return {
                "domain": Kind(int(frame.gvals[G.KIND])).name.lower(),
                "source": "ux_guard",
                "rule_agrees": True,
                "rule_top_row": ai_top_row,
                "premise": "",
                "summary": ux_msg[0],
            }

        legal_rows = [int(a["row"]) for a in unbanned]
        decision = self.extractor.classify(frame, legal_rows)

        pack = load_character_pack(frame_char)
        if decision is not None and pack is not None:
            obs = self.extractor.build_obs(frame, decision)
            return self._explain_defect(obs, actions, unbanned, rank_of_row, pack, lang)

        if decision is not None:
            obs = self.extractor.build_obs(frame, decision)
            return self._explain_generic_ooc(obs, actions, unbanned, lang)

        if not frame.gvals[G.IN_COMBAT] and int(frame.gvals[G.KIND]) == int(Kind.REST):
            return self._explain_rest(frame, actions, unbanned, lang)

        return self._explain_confidence_only(frame, unbanned, lang)

    # ------------------------------------------------------------------
    # Plan 1: Compact Premise Dashboard (1-line visual context bar)
    # ------------------------------------------------------------------
    def _build_defect_premise(self, obs: Mapping[str, Any], pack: CharacterRulePack, lang: str) -> str:
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))
        act_idx = int(obs.get("act_index", 0))
        act_floor = int(obs.get("act_floor", 0))

        is_defect = pack.character == "DEFECT"
        groups = getattr(pack.policy, "groups", None) or {}
        early_line = getattr(pack.policy, "early_skip_line", 11)
        tempo_grp = defect_policy.EARLY_TEMPO if is_defect else groups.get("EARLY_TEMPO", frozenset())
        draw_grp = defect_policy.DRAW if is_defect else groups.get("DRAW", frozenset())
        tempo_cnt = defect_policy.count_group(obs, tempo_grp)
        draw_cnt = defect_policy.count_group(obs, draw_grp)

        if domain == "card_reward":
            early_cap = act_idx == 0 and act_floor >= 4
            deck_line = early_line if early_cap else int(pack.tiers.get("card_reward", {}).get("thresholds", {}).get("deck_line", 18))
            if is_defect:
                frost_cnt = defect_policy.count_group(obs, defect_policy.FROST)
                focus_cnt = defect_policy.count_group(obs, defect_policy.FOCUS)
                if zh:
                    cap_txt = f"已到精简线，超{deck_line}张多跳过" if deck_size >= deck_line else f"超{deck_line}张后开始少拿"
                    if act_idx == 0:
                        return (
                            f"当前牌组：产冰牌 {frost_cnt}张 · 集中牌 {focus_cnt}张 · "
                            f"前期输出 {tempo_cnt}张 · 共 {deck_size} 张牌（{cap_txt}）"
                        )
                    return (
                        f"当前牌组：产冰牌 {frost_cnt}张 · 集中牌 {focus_cnt}张 · "
                        f"过牌 {draw_cnt}张 · 共 {deck_size} 张牌（{cap_txt}）"
                    )
                deck_txt = f"Deck {deck_size} (skip past {deck_line})"
                if act_idx == 0:
                    return f"Deck now: Frost {frost_cnt} · Focus {focus_cnt} · Early dmg {tempo_cnt} · {deck_txt}"
                return f"Deck now: Frost {frost_cnt} · Focus {focus_cnt} · Draw {draw_cnt} · {deck_txt}"

            meta = character_policies.CHARACTER_META.get(pack.character, {})
            parts = []
            for g_zh, g_en, g_key, _ in meta.get("gauges", ()):
                cnt = defect_policy.count_group(obs, groups.get(g_key, frozenset()))
                parts.append(f"{g_zh}牌 {cnt}张" if zh else f"{g_en} {cnt}")
            if act_idx == 0:
                parts.append(f"前期输出 {tempo_cnt}张" if zh else f"Early dmg {tempo_cnt}")
            else:
                parts.append(f"过牌 {draw_cnt}张" if zh else f"Draw {draw_cnt}")
            if zh:
                cap_txt = f"已到精简线，超{deck_line}张多跳过" if deck_size >= deck_line else f"超{deck_line}张后开始少拿"
                parts.append(f"共 {deck_size} 张牌（{cap_txt}）")
                return "当前牌组：" + " · ".join(parts)
            parts.append(f"{deck_size} cards (skip past {deck_line})")
            return "Deck now: " + " · ".join(parts)

        if domain == "map":
            pots = min(2, int(obs.get("potion_count", 0)))
            base_line = float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56))
            eff_line = base_line - 0.07 * pots
            eff_pct = int(round(eff_line * 100))
            shop_gold = max(180, int(pack.tiers.get("map", {}).get("thresholds", {}).get("shop_gold", 155)))
            near_shop = any(
                c.get("point_type") == "Shop" or int((c.get("route") or {}).get("shop_dist", -1)) in (0, 1, 2)
                for c in obs.get("candidates", ())
            )
            if zh:
                pot_txt = f"，有{pots}瓶药水托底" if pots > 0 else ""
                hp_state = (
                    f"够打精英，建议血线 {eff_pct}% 以上{pot_txt}"
                    if hp_frac >= eff_line
                    else f"偏低，建议先找火堆，打精英需 {eff_pct}% 以上{pot_txt}"
                )
                gold_txt = f" · 金币 {gold}（前面有商店够消费）" if (near_shop and gold >= shop_gold) else f" · 金币 {gold}"
                return f"当前状态：血量 {hp_pct}%（{hp_state}）{gold_txt}"
            pot_txt = f", {pots} pot" if pots > 0 else ""
            hp_state = f"safe for elites ≥{eff_pct}%{pot_txt}" if hp_frac >= eff_line else f"low HP <{eff_pct}%{pot_txt}"
            gold_txt = f" · Gold {gold} (shop ahead)" if (near_shop and gold >= shop_gold) else f" · Gold {gold}"
            return f"State now: HP {hp_pct}% ({hp_state}){gold_txt}"

        if sub == "shop_relic":
            curses = int(obs.get("curse_status_count", 0))
            basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
            if is_defect:
                frost_cnt = defect_policy.count_group(obs, defect_policy.FROST)
                g_txt = f"产冰牌 {frost_cnt}张 · " if zh else f"Frost {frost_cnt} · "
            else:
                meta = character_policies.CHARACTER_META.get(pack.character, {})
                gauges = meta.get("gauges", ())
                if gauges:
                    g_zh, g_en, g_key, _ = gauges[0]
                    cnt = defect_policy.count_group(obs, groups.get(g_key, frozenset()))
                    g_txt = f"{g_zh}牌 {cnt}张 · " if zh else f"{g_en} {cnt} · "
                else:
                    g_txt = ""
            if zh:
                c_part = f"诅咒牌 {curses}张 · " if curses > 0 else ""
                return f"当前资源：金币 {gold} · {c_part}基础打击/防御 {basics}张 · {g_txt}共 {deck_size} 张牌"
            c_part = f"Curses {curses} · " if curses > 0 else ""
            return f"Shop state: Gold {gold} · {c_part}Basics {basics} · {g_txt}{deck_size} cards"

        # Ancient event / Treasure
        boss = _boss_display(obs, lang)
        if zh:
            boss_part = f" · 关底 Boss「{boss}」" if boss else ""
            return f"当前状态：第 {act_idx + 1} 幕 · 血量 {hp_pct}% · 共 {deck_size} 张牌 · 金币 {gold}{boss_part}"
        boss_part = f" · Boss {boss}" if boss else ""
        return f"State now: Act {act_idx + 1} · HP {hp_pct}% · {deck_size} cards · Gold {gold}{boss_part}"

    # ------------------------------------------------------------------
    # Two-layer explanations: Top-level principle + Situational adjustments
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

        rule_ranked = sorted(evals.keys(), key=lambda r: (-evals[r]["total"], r))
        rule_top_row = rule_ranked[0]
        ai_top_row = int(unbanned[0]["row"])
        rule_agrees = ai_top_row == rule_top_row

        ai_second_row = next((int(a["row"]) for a in unbanned[1:] if int(a["row"]) in evals), None)
        by_row = {int(a["row"]): a for a in actions}

        # When our explainability model disagrees with AI's #1 choice, stay honestly silent:
        # never expose internal "rules vs AI" jargon and never stick contradictory negative tags on #1.
        if not rule_agrees:
            top_item = by_row.get(ai_top_row)
            if top_item is not None and ai_top_row in evals:
                top_item["detail"] = self._build_uncertain_detail(
                    obs=obs,
                    top_ev=evals[ai_top_row],
                    ref_ev=evals.get(ai_second_row) if ai_second_row is not None else None,
                    prob=float(top_item.get("prob", 0.0)),
                    pack=pack,
                    lang=lang,
                )
            return {
                "domain": obs.get("sub_domain") or domain,
                "source": f"{pack.character.lower()}_rules",
                "rule_agrees": None,
                "rule_top_row": None,
                "premise": self._build_defect_premise(obs, pack, lang),
                "summary": ("原因暂不确定（AI 综合全局判断）" if zh else "Uncertain reason (AI holistic read)"),
            }

        top_ev = evals[ai_top_row]
        ref_for_top_ev = evals.get(ai_second_row) if ai_second_row is not None else None
        top_principle = self._build_top_principle(obs, top_ev, ref_for_top_ev, pack, lang)

        for row, ev in evals.items():
            item = by_row.get(row)
            if item is None:
                continue
            is_ai_top = row == ai_top_row
            item["rule_top"] = is_ai_top
            ref_row = ai_second_row if is_ai_top else ai_top_row
            ref_ev = evals.get(ref_row) if ref_row is not None and ref_row != row else None

            if is_ai_top:
                reason, short = self._build_top1_situational_reason(obs, ev, ref_ev, pack, lang)
            else:
                reason = self._build_runnerup_drawback(obs, ev, ref_ev, pack, lang)
                short = ""

            item["reason"] = reason
            item["reason_short"] = (short[:16] if not zh else short[:10]) if is_ai_top else ""
            item["detail"] = self._build_defect_detail(
                obs=obs,
                row=row,
                ev=ev,
                ref_row=ref_row,
                ref_ev=ref_ev,
                evals=evals,
                ai_top_row=ai_top_row,
                rule_top_row=rule_top_row,
                rule_agrees=True,
                rank_of_row=rank_of_row,
                prob=float(item.get("prob", 0.0)),
                pack=pack,
                lang=lang,
                top_principle=top_principle,
            )

        return {
            "domain": obs.get("sub_domain") or domain,
            "source": f"{pack.character.lower()}_rules",
            "rule_agrees": True,
            "rule_top_row": ai_top_row,
            "premise": self._build_defect_premise(obs, pack, lang),
            "summary": top_principle,
        }

    def _build_top_principle(
        self,
        obs: Mapping[str, Any],
        top_ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> str:
        """Layer 1: Clear, plain-spoken top-level principle shown in the HUD banner."""
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        cand = top_ev["candidate"]
        act_idx = int(obs.get("act_index", 0))
        act_num = act_idx + 1
        hp_frac = float(obs.get("hp_frac") or 0.0)
        gold = int(obs.get("gold", 0))

        if domain == "map":
            pt = cand.get("point_type") or ""
            pots = min(2, int(obs.get("potion_count", 0)))
            eff_line = float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56)) - 0.07 * pots
            shop_gold = max(180, int(pack.tiers.get("map", {}).get("thresholds", {}).get("shop_gold", 155)))
            if pt == "Elite" and hp_frac >= eff_line:
                return "走图思路：血量够的时候优先打精英，多拿遗物滚雪球" if zh else "Route plan: fight Elites while healthy to snowball relics"
            if hp_frac < eff_line:
                return "走图思路：血量偏低，优先找最近的火堆回血、少打架保命" if zh else "Route plan: prioritize nearby Rest & fewer fights at low HP"
            if pt == "Shop" and gold >= shop_gold:
                return "走图思路：手里金币很宽裕，顺路进商店把钱花成战力" if zh else "Route plan: visit Shop when gold is ample"
            if pt == "RestSite":
                return "走图思路：先去火堆回血或者升级核心牌" if zh else "Route plan: take Rest for healing or key upgrades"
            return "走图思路：血量健康，优先走精英多、收益高的路线" if zh else "Route plan: favor higher-elite routes while healthy"

        if domain == "card_reward":
            if cand.get("alt") == "SKIP":
                act_floor = int(obs.get("act_floor", 0))
                early_line = getattr(pack.policy, "early_skip_line", 11)
                deck_line = early_line if (act_idx == 0 and act_floor >= 4) else int(
                    pack.tiers.get("card_reward", {}).get("thresholds", {}).get("deck_line", 18)
                )
                return (
                    f"选牌思路：牌组超过 {deck_line} 张后要控制张数，不够强的牌直接跳过"
                    if zh
                    else f"Draft plan: past {deck_line} cards, skip mediocre offers"
                )
            cname = cand.get("card_name")
            cdisp = _cand_short_label(domain, cand, lang)
            pct = pack.top_percentile("card_reward", act_idx, cname)
            life_full, _, _ = pack.card_lifecycle(cname, act_idx, lang)
            base_diff = (top_ev["beta"] + top_ev["offset"]) - ((ref_ev["beta"] + ref_ev["offset"]) if ref_ev else 0.0)
            if pct is not None and pct <= 35:
                tail = f"，{life_full}" if life_full else ""
                return (
                    f"整体强度：{_q(cdisp, zh)}在第 {act_num} 幕选牌排前 {pct}%{tail}"
                    if zh
                    else f"Card strength: {_q(cdisp, zh)} is top {pct}% in Act {act_num}"
                )
            if base_diff < 0.25:
                return (
                    f"整体强度：{_q(cdisp, zh)}单牌和另外两张差不多，但更贴合你现在的牌组"
                    if zh
                    else f"Card strength: {_q(cdisp, zh)} wins via current deck synergy"
                )
            return (
                f"整体强度：{_q(cdisp, zh)}在第 {act_num} 幕单牌质量领先其他选项"
                if zh
                else f"Card strength: {_q(cdisp, zh)} leads in Act {act_num} base value"
            )

        if sub != "shop_relic":
            rname = cand.get("relic_name")
            rdisp = _cand_short_label(domain, cand, lang)
            pct = pack.top_percentile("ancient_event", act_idx, rname)
            if pct is not None and pct <= 35:
                return (
                    f"整体强度：{_q(rdisp, zh)}在第 {act_num} 幕所有先古遗物里排前 {pct}%"
                    if zh
                    else f"Relic strength: {_q(rdisp, zh)} is top {pct}% in Act {act_num}"
                )
            return (
                f"整体强度：{_q(rdisp, zh)}在第 {act_num} 幕综合表现明显强于另外两个"
                if zh
                else f"Relic strength: {_q(rdisp, zh)} leads in Act {act_num} relic value"
            )

        kind = cand.get("kind", "")
        if kind == "shop_removal":
            return "商店思路：有便宜删牌机会时，优先删掉诅咒或基础打击/防御" if zh else "Shop plan: purge curses or basic strikes/defends when cheap"
        if kind == "proceed":
            return "商店思路：这轮货架性价比不够高，留着金币等下个商店更划算" if zh else "Shop plan: save gold when shop offers are weak"
        if kind == "shop_potion":
            return "商店思路：血量偏低时优先买瓶药水，关键战用来保命" if zh else "Shop plan: buy a safety potion at low HP"
        return "商店思路：优先把金币花在强力核心遗物或高质量单牌上" if zh else "Shop plan: spend gold on core relics or top cards"

    def _build_top1_situational_reason(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> tuple[str, str]:
        """Layer 2 for AI #1: natural, easy-to-read positive reasons explaining WHY AI picks #1."""
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        cand = ev["candidate"]
        ref_cand = ref_ev["candidate"] if ref_ev else None
        ref_contribs = ref_ev["contribs"] if ref_ev else {}
        act_idx = int(obs.get("act_index", 0))
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))

        base_diff = (ev["beta"] + ev["offset"]) - ((ref_ev["beta"] + ref_ev["offset"]) if ref_ev else 0.0)

        # Collect strictly positive situational diffs (ev > ref_ev)
        pos_notes: list[tuple[float, str, str]] = []
        for fn, _ in pack.policy.TERMS[domain]:
            tname = fn.__name__
            diff = float(ev["contribs"].get(tname, 0.0)) - float(ref_contribs.get(tname, 0.0))
            if diff <= 0.16:
                continue
            note, short = self._positive_term_phrase(domain, tname, obs, cand, ref_cand, pack, lang)
            if note:
                pos_notes.append((diff, note, short))
        pos_notes.sort(key=lambda x: -x[0])

        if domain == "map":
            if pos_notes:
                parts = [n for _, n, _ in pos_notes[:2]]
                short = pos_notes[0][2]
                return ("具体原因：" + "；".join(parts) if zh else "Why here: " + "; ".join(parts)), short
            pe, pr = _path_counts(cand)
            if pe is not None:
                return (
                    f"具体原因：走这条路最多能打 {pe} 个精英、进 {pr} 个火堆" if zh else f"Path max: {pe} elites / {pr} rests",
                    f"最多{pe}精英" if (zh and pe > 0) else (f"{pe}E/{pr}R" if not zh else ""),
                )
            return "", ""

        if domain == "card_reward":
            if cand.get("alt") == "SKIP":
                best_ev = self._best_offered_card_ev({k: v for k, v in ((0, ref_ev),) if v is not None}) if ref_ev else None
                weak_note = ""
                if best_ev is not None:
                    b_grade = pack.grade("card_reward", act_idx, best_ev["candidate"].get("card_name"))
                    if b_grade in ("C", "D"):
                        weak_note = "，而且这三张牌都不够强" if zh else " & offers are weak"
                return (
                    f"具体原因：现在牌组已有 {deck_size} 张牌{weak_note}，再拿只会让你更难抽到核心牌"
                    if zh
                    else f"Deck already has {deck_size} cards{weak_note}; skipping keeps draws clean",
                    "牌多宜跳过" if zh else "Skip bloat",
                )
            _, life_short, _ = pack.card_lifecycle(cand.get("card_name"), act_idx, lang)
            top_sit_diff = pos_notes[0][0] if pos_notes else 0.0
            # Choose screen capsule by whichever driver actually dominates (base quality vs situational bonus)
            if pos_notes:
                parts = [n for _, n, _ in pos_notes[:2]]
                if base_diff >= max(1.6, top_sit_diff * 1.4):
                    reason_zh = "具体原因：单牌质量明显压过另外两张；另外" + "，".join(parts)
                    short = life_short or pos_notes[0][2]
                else:
                    reason_zh = "具体原因：" + "；".join(parts)
                    short = pos_notes[0][2]
                return (reason_zh if zh else "Why here: " + "; ".join(parts)), short
            return (
                "具体原因：单牌质量明显压过另外两张，不需要特殊配合也很强" if zh else "Base card quality clearly leads the pack",
                life_short or ("强力好牌" if zh else "Top card"),
            )

        if sub != "shop_relic":
            _, r_short, _ = _relic_strength_text(pack, "ancient_event", act_idx, cand.get("relic_name"), lang)
            top_sit_diff = pos_notes[0][0] if pos_notes else 0.0
            if pos_notes:
                parts = [n for _, n, _ in pos_notes[:2]]
                if base_diff >= max(1.6, top_sit_diff * 1.4):
                    reason_zh = "具体原因：这件遗物本身明显更强；另外" + "，".join(parts)
                    short = r_short or pos_notes[0][2]
                else:
                    reason_zh = "具体原因：" + "；".join(parts)
                    short = pos_notes[0][2]
                return (reason_zh if zh else "Why here: " + "; ".join(parts)), short
            return (
                "具体原因：单看遗物本身强度就明显领先另外两个" if zh else "Base relic strength leads clearly",
                r_short or ("最强遗物" if zh else "Top gift"),
            )

        # Shop #1
        kind = cand.get("kind", "")
        price = int(cand.get("price", 0))
        if kind == "shop_removal":
            curses = int(obs.get("curse_status_count", 0))
            c_names, _ = _format_card_counter(obs.get("curse_status_cards") or {}, lang)
            if curses > 0:
                return (
                    f"具体原因：花 {price} 金删掉{c_names or f'{curses}张诅咒牌'}，比买其他货更赚" if zh else f"Purge curses for {price}g",
                    f"{price}金删诅咒" if zh else f"Purge {price}g",
                )
            return (
                f"具体原因：花 {price} 金删掉一张基础打击/防御，以后更容易抽到核心牌" if zh else f"Trim a basic card for {price}g",
                f"{price}金删牌" if zh else f"Trim {price}g",
            )
        if kind == "proceed":
            return (
                f"具体原因：这轮货架性价比都不够高，留着 {gold} 金去下个商店再花" if zh else f"Save {gold}g for next shop",
                f"留{gold}金" if zh else f"Save {gold}g",
            )
        if pos_notes:
            parts = [n for _, n, _ in pos_notes[:2]]
            p_tag = f"（只要 {price} 金）" if (zh and price > 0 and f"{price}" not in parts[0]) else ""
            return ("具体原因：" + "；".join(parts) + p_tag if zh else "Why here: " + "; ".join(parts)), pos_notes[0][2]
        if price > 0:
            return (
                f"具体原因：花 {price} 金买这件性价比最高" if zh else f"Best gold value in shop ({price}g)",
                f"{price}金最值" if zh else f"Best {price}g",
            )
        return ("具体原因：当前货架里最划算的选择" if zh else "Best shop option"), ("最划算" if zh else "Best")

    def _positive_term_phrase(
        self,
        domain: str,
        tname: str,
        obs: Mapping[str, Any],
        cand: Mapping[str, Any],
        ref_cand: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> tuple[str, str]:
        """Plain-spoken, positive-polarity situational reason for #1 (used only when diff > 0)."""
        zh = lang == "zh"
        hp_pct = int(round(float(obs.get("hp_frac") or 0.0) * 100))
        hp, max_hp = int(obs.get("hp", 0)), int(obs.get("max_hp", 0))
        hp_detail = f"{hp_pct}%（{hp}/{max_hp}）" if max_hp > 0 else f"{hp_pct}%"
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))

        if domain == "map":
            rt = cand.get("route") or {}
            ref_rt = (ref_cand.get("route") or {}) if ref_cand else {}
            pe, pr = _path_counts(cand)
            rpe, rpr = _path_counts(ref_cand)
            pots = min(2, int(obs.get("potion_count", 0)))
            eff_pct = int(round((float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56)) - 0.07 * pots) * 100))
            if tname == "elite":
                if cand.get("point_type") == "Elite":
                    return (
                        f"你现在血量 {hp_detail} 够打精英，趁血多先吃精英遗物" if zh else f"HP {hp_pct}% ≥ {eff_pct}% elite line",
                        "血够打精英" if zh else "Fight Elite",
                    )
                return (
                    f"你现在血量只有 {hp_detail}，先避开直接硬打精英更安全" if zh else f"HP {hp_pct}% low: skip Elite",
                    "低血避精英" if zh else "Avoid Elite",
                )
            if tname == "route_elites":
                if pe is not None and rpe is not None and pe > rpe:
                    d = pe - rpe
                    return (
                        f"走这条路最多能打 {pe} 个精英，比另一条多 {d} 个" if zh else f"Up to {pe} elites (+{d})",
                        f"多打{d}精英" if zh else f"+{d} Elites",
                    )
                if pe is not None and pe > 0:
                    return (
                        f"走这条路最多能打 {pe} 个精英，拿遗物机会更多" if zh else f"Up to {pe} elites on path",
                        f"最多{pe}精英" if zh else f"{pe} Elites",
                    )
                return ("这条路后续打精英的机会更多" if zh else "More elite opportunities", "精英更多" if zh else "More elites")
            if tname == "rest_distance":
                rd = int(rt.get("rest_dist", -1))
                if rd == 0:
                    return ("直接进火堆，能立刻回血或升级核心牌" if zh else "Immediate Rest site", "进火堆回复" if zh else "Rest now")
                if rd > 0:
                    return (
                        f"只走 {rd} 步就能到火堆回血，血线更安全" if zh else f"Rest in {rd} steps",
                        f"{rd}步到火堆" if zh else f"Rest in {rd}",
                    )
                return ("这条路离火堆更近，方便回血" if zh else "Closer to Rest", "离火堆更近" if zh else "Near Rest")
            if tname == "route_rests":
                if pr is not None and rpr is not None and pr > rpr:
                    return (
                        f"这条路最多有 {pr} 个火堆（比另一条多 {pr - rpr} 个），回血升级更宽松" if zh else f"Up to {pr} rests (+{pr - rpr})",
                        f"多{pr - rpr}个火堆" if zh else f"+{pr - rpr} Rest",
                    )
                if pr is not None and pr > 0:
                    return (f"这条路最多能进 {pr} 个火堆，容错更高" if zh else f"Up to {pr} rests ahead", f"最多{pr}火堆" if zh else f"{pr} Rests")
                return ("这条路后续火堆更多" if zh else "More rests ahead", "火堆更多" if zh else "More rests")
            if tname == "funded_shop":
                sd = int(rt.get("shop_dist", -1))
                if cand.get("point_type") == "Shop":
                    return (f"手里有 {gold} 金，正好进商店买强力遗物或删牌" if zh else f"{gold}g Shop visit", f"{gold}金进店" if zh else "Shop now")
                return (f"手里有 {gold} 金，走 {sd} 步就能顺路进商店" if zh else f"{gold}g, Shop in {sd}", "顺路进商店" if zh else "Near Shop")
            if tname == "early_fight":
                return ("前 5 层打普通怪容易白掉血，走这边更省血" if zh else "Avoids early combat HP drain", "避前期小怪" if zh else "Skip fight")
            if tname == "unknown_room":
                return ("问号房间不确定性太大，走这边收益更稳定" if zh else "Avoids volatile ? room", "避问号赌博" if zh else "Skip ?")
            if tname == "elite_safety":
                return ("到火堆前不用硬顶精英，不容易暴毙" if zh else "Safer path before Rest", "稳妥进火堆" if zh else "Safe path")
            if tname == "boss_pressure":
                fb, rfb = int(rt.get("fights_to_boss", -1)), int(ref_rt.get("fights_to_boss", -1))
                if fb >= 0 and rfb > fb:
                    return (
                        f"打 Boss 前能少打 {rfb - fb} 场战斗，省下更多血量" if zh else f"{rfb - fb} fewer fights to Boss",
                        f"少打{rfb - fb}场战" if zh else f"-{rfb - fb} fights",
                    )
                return ("打 Boss 前要打的架更少，更省血" if zh else "Fewer fights to Boss", "少打架省血" if zh else "Less fights")
            return "", ""

        if domain == "card_reward":
            is_defect = pack.character == "DEFECT"
            groups = getattr(pack.policy, "groups", None) or {}
            cmeta = character_policies.CHARACTER_META.get(pack.character, {})
            syn_terms = cmeta.get("synergy_terms", {})
            if tname == "upgraded":
                return ("这张牌自带升级，省下 1 次火堆升级机会" if zh else "Pre-upgraded (saves Smith)", "自带升级" if zh else "Upgraded")
            if tname == "duplicates":
                return ("牌组里还没有这张牌，不会因为重复而卡手" if zh else "Fresh copy (no duplicate)", "无重复" if zh else "No dup")
            if tname == "frost_gap":
                _, fc = _deck_group_names(obs, defect_policy.FROST, lang)
                if fc == 0:
                    return ("牌组里现在还没有产冰牌，先拿它把冰球防御搭起来" if zh else "0 Frost cards yet: start defense", "补产冰防御" if zh else "Need Frost")
                return (f"牌组里目前只有 {fc} 张产冰牌，再补一张防御更稳" if zh else f"Builds Frost block ({fc}/4)", "补产冰防御" if zh else "Need Frost")
            if tname == "focus_engine":
                fnm, _ = _deck_group_names(obs, defect_policy.FROST, lang)
                return (
                    f"你牌组里已有{fnm or '产冰牌'}，拿它加集中能直接放大冰球格挡" if zh else f"Boosts your {fnm or 'Frost'}",
                    "配冰补集中" if zh else "Focus+Frost",
                )
            if tname in ("orb_engine", "frost_payoff"):
                onm, _ = _deck_group_names(obs, defect_policy.FROST | defect_policy.FOCUS, lang)
                return (
                    f"你牌组里已有{onm or '充能球牌'}，拿它能直接打出配合" if zh else f"Synergy with {onm or 'orb cards'}",
                    "配充能球" if zh else "Orb syn",
                )
            if tname == "damage_gap":
                tgrp = defect_policy.EARLY_TEMPO if is_defect else groups.get("EARLY_TEMPO", frozenset())
                _, tc = _deck_group_names(obs, tgrp, lang)
                return (
                    f"第 1 幕前期伤害还不够（目前只有 {tc} 张），先拿它方便打精英" if zh else f"Needs Act 1 tempo ({tc}/4)",
                    "补前期伤害" if zh else "A1 damage",
                )
            if tname == "block_gap":
                if hp_pct < 65:
                    return (
                        f"你现在血量偏低（{hp_detail}），这张牌能直接加格挡帮你少掉血" if zh else f"Low HP ({hp_pct}%): adds Block",
                        "加格挡保血" if zh else "Adds Block",
                    )
                return (
                    f"你现在血量 {hp_detail}，这张牌自带格挡能帮你少掉血" if zh else f"Adds Block to save HP ({hp_pct}%)",
                    "带格挡省血" if zh else "Adds Block",
                )
            if tname == "draw_gap":
                return ("牌组里过牌手段偏少，拿它能防手牌卡死" if zh else "Fills draw gap", "补过牌" if zh else "Adds Draw")
            if tname == "costly_curve":
                return ("牌组里高费牌偏多，拿它能让费用运转更顺手" if zh else "Smooths high-cost curve", "润滑费用" if zh else "Smooth cost")
            if tname == "status_engine":
                aeon = "AEONGLASS_BOSS" in (obs.get("boss_name"), obs.get("second_boss_name"))
                mnm, _ = _deck_group_names(obs, defect_policy.STATUS_MAKERS, lang)
                if aeon:
                    bzh = display_name("encounter", "AEONGLASS_BOSS", lang)
                    return (f"这幕关底 Boss 是{_q(bzh, zh)}会塞状态牌，这张牌正好克它" if zh else f"Counters {bzh}", f"克{bzh}" if zh else "Boss counter")
                return (f"你手里已有{mnm or '会塞状态牌的卡'}，拿它正好能打配合" if zh else f"Synergy with {mnm or 'statuses'}", "状态牌配合" if zh else "Status syn")
            if tname in ("skip_thick", "early_skip"):
                if cand.get("alt") == "SKIP":
                    return (f"现在牌组已有 {deck_size} 张牌，跳过避免以后抽不到核心牌" if zh else f"Deck {deck_size}: skip", "牌多宜跳过" if zh else "Skip bloat")
                return "", ""
            if tname in syn_terms:
                m_key, m_zh, m_en, s_zh, s_en, _ = syn_terms[tname]
                m_names, m_cnt = _deck_group_names(obs, groups.get(m_key, frozenset()), lang)
                if tname.endswith("_gap"):
                    return (f"牌组里{m_zh}牌还不够（目前 {m_cnt} 张），先补一张把体系搭起来" if zh else f"Fills {m_en} gap ({m_cnt})", s_zh if zh else s_en)
                return (
                    f"你牌组里已有{m_names or f'{m_cnt}张{m_zh}牌'}，拿它能打出很强配合" if zh else f"Synergy with {m_names or m_en}",
                    s_zh if zh else s_en,
                )
            return "", ""

        # Relic / Shop
        price = int(cand.get("price", 0))
        if tname == "ancient_health":
            return (f"你现在血量偏低（{hp_detail}），选回血或加血上限的遗物更稳" if zh else f"Low HP ({hp_pct}%): recovery gift", "低血选回复" if zh else "Recovery")
        if tname == "ancient_tempo":
            return (f"现在只有 {deck_size} 张牌，直接加前期战力的遗物收益很大" if zh else f"Thin deck ({deck_size}): tempo gift", "前期加战力" if zh else "Tempo gift")
        if tname == "shop_orb":
            onm, _ = _deck_group_names(obs, defect_policy.FROST | defect_policy.FOCUS, lang)
            return (f"能直接强化你牌组里的{onm or '充能球体系'}" if zh else f"Boosts your {onm or 'orb engine'}", "充能球核心" if zh else "Orb core")
        if tname == "shop_synergy":
            cmeta = character_policies.CHARACTER_META.get(pack.character, {})
            return (
                cmeta.get("relic_synergy_zh" if zh else "relic_synergy_en", "非常适合你这个职业的核心遗物" if zh else "Core class relic"),
                cmeta.get("relic_short_zh" if zh else "relic_short_en", "职业核心" if zh else "Class core"),
            )
        if tname == "shop_defense":
            return (f"你现在血量偏低（{hp_detail}），买保命减伤遗物很值" if zh else f"Low HP ({hp_pct}%): defense relic", "保命遗物" if zh else "Defense")
        if tname == "shop_potion":
            return (f"血量偏低（{hp_detail}）且有空药水格，花 {price} 金买瓶药水救急" if zh else f"Low HP: safety potion ({price}g)", "买药水保命" if zh else "Potion")
        if tname == "shop_card_bargain":
            return (f"花 {price} 金买这张强牌性价比很高" if zh else f"Strong card bargain ({price}g)", f"{price}金强牌" if zh else "Bargain")
        if tname == "shop_price" and price > 0:
            return (f"售价 {price} 金比较划算" if zh else f"Better price ({price}g)", f"{price}金划算" if zh else f"{price}g")
        return "", ""

    def _build_runnerup_drawback(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> str:
        """Clear plain-spoken reason why #2/#3 loses to #1, or empty if close."""
        if ref_ev is None:
            return ""
        zh = lang == "zh"
        domain = obs["domain"]
        cand = ev["candidate"]
        ref_cand = ref_ev["candidate"]
        ref_lbl = _cand_short_label(domain, ref_cand, lang)
        ref_contribs = ref_ev["contribs"]

        neg_terms: list[tuple[float, str]] = []
        for fn, _ in pack.policy.TERMS[domain]:
            tname = fn.__name__
            diff = float(ev["contribs"].get(tname, 0.0)) - float(ref_contribs.get(tname, 0.0))
            if diff >= -0.25:
                continue
            neg_terms.append((diff, tname))
        neg_terms.sort(key=lambda x: x[0])

        base_diff = (ev["beta"] + ev["offset"]) - (ref_ev["beta"] + ref_ev["offset"])

        if domain == "map":
            if neg_terms:
                tname = neg_terms[0][1]
                rt = cand.get("route") or {}
                ref_rt = ref_cand.get("route") or {}
                pe, pr = _path_counts(cand)
                rpe, rpr = _path_counts(ref_cand)
                if tname == "route_elites" and pe is not None and rpe is not None and pe < rpe:
                    return f"走这条路最多只能打 {pe} 个精英（少 {rpe - pe} 个）" if zh else f"Only {pe} elites max (-{rpe - pe})"
                if tname == "elite":
                    return (
                        "现在血量偏低，直接硬打精英风险太大" if cand.get("point_type") == "Elite" else "现在血够打精英，走这边错失遗物机会"
                    ) if zh else ("Too risky at low HP" if cand.get("point_type") == "Elite" else "Misses immediate Elite")
                if tname == "rest_distance":
                    rd = int(rt.get("rest_dist", -1))
                    return f"离最近火堆更远（还要走 {rd} 步）" if (zh and rd >= 0) else ("离火堆更远" if zh else "Further from Rest")
                if tname == "boss_pressure":
                    fb, rfb = int(rt.get("fights_to_boss", -1)), int(ref_rt.get("fights_to_boss", -1))
                    if fb > rfb >= 0:
                        return f"见 Boss 前要多打 {fb - rfb} 场战斗，更费血" if zh else f"+{fb - rfb} fights to Boss"
                if tname == "early_fight":
                    return "前 5 层打普通怪容易白掉血" if zh else "Early combat HP drain"
                if tname == "unknown_room":
                    return "问号房间不确定性大，不如另一条稳" if zh else "High-variance ? room"
                if tname == "elite_safety":
                    return "到火堆前还要硬顶精英，风险更大" if zh else "Riskier path to Rest"
                if tname == "funded_shop":
                    return "手里有钱但这条路离商店更远" if zh else "Further from Shop"
                if tname == "route_rests" and pr is not None and rpr is not None and pr < rpr:
                    return f"这条路最多只有 {pr} 个火堆" if zh else f"Only {pr} rests max"
            return ""

        if domain == "card_reward":
            if cand.get("alt") == "SKIP":
                return (
                    f"这轮有强牌{_q(ref_lbl, zh)}，直接拿比跳过划算" if zh else f"Strong offer {_q(ref_lbl, zh)} up"
                ) if ref_cand.get("kind") == "pick" else ""
            if neg_terms and neg_terms[0][0] <= base_diff:
                tname = neg_terms[0][1]
                copies = int(cand.get("copies_in_deck", 0))
                if tname == "duplicates" and copies > 0:
                    return f"牌组里已有 {copies} 张同名牌，再拿容易卡手" if zh else f"Already {copies}x in deck"
                if tname == "costly_curve":
                    return "牌组里高费牌已经不少，再拿容易卡费用" if zh else "Clunky high-cost curve"
                if tname in ("skip_thick", "early_skip"):
                    return f"现在已有 {int(obs.get('deck_size', 0))} 张牌，拿它会稀释核心抽牌" if zh else "Dilutes thick deck"
                if tname == "upgraded":
                    return f"没升级，不如自带升级的{_q(ref_lbl, zh)}" if zh else "Unupgraded vs #1"
            if base_diff <= -0.45:
                return f"单牌质量明显不如{_q(ref_lbl, zh)}" if zh else f"Weaker base than {_q(ref_lbl, zh)}"
            return ""

        # Relic / Shop
        price = int(cand.get("price", 0))
        if neg_terms and neg_terms[0][1] == "shop_price" and price >= 180:
            return f"要花 {price} 金，性价比偏低" if zh else f"Expensive ({price}g)"
        if base_diff <= -0.5:
            return f"整体强度不如{_q(ref_lbl, zh)}" if zh else f"Weaker than {_q(ref_lbl, zh)}"
        return ""

    def _build_uncertain_detail(
        self,
        *,
        obs: Mapping[str, Any],
        top_ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        prob: float,
        pack: CharacterRulePack,
        lang: str,
    ) -> dict[str, Any]:
        """Neutral objective-facts Thinking Card when AI's reasoning is outside distilled laws."""
        zh = lang == "zh"
        domain = obs["domain"]
        cand = top_ev["candidate"]
        ref_cand = ref_ev["candidate"] if ref_ev else None
        self_lbl = _cand_short_label(domain, cand, lang)
        ref_lbl = _cand_short_label(domain, ref_cand, lang) if ref_cand else ""

        factors: list[dict[str, Any]] = []
        if domain == "map":
            pe, pr = _path_counts(cand)
            rpe, rpr = _path_counts(ref_cand)
            rt = cand.get("route") or {}
            ref_rt = (ref_cand.get("route") or {}) if ref_cand else {}
            if pe is not None:
                cmp_e = f"（对比线最多 {rpe} 精英）" if (zh and rpe is not None) else ""
                factors.append({
                    "label": (f"本线最多可打 {pe} 精英 / {pr} 火堆{cmp_e}" if zh else f"Path max: {pe} elites / {pr} rests"),
                    "impact": min(1.0, max(0.3, pe / 4.0)),
                    "strength": f"{pe}精/{pr}火" if zh else f"{pe}E/{pr}R",
                    "positive": (rpe is None or pe >= rpe),
                })
            rd, rrd = int(rt.get("rest_dist", -1)), int(ref_rt.get("rest_dist", -1))
            if rd >= 0:
                cmp_r = f"（对比线 {rrd} 步）" if (zh and rrd >= 0) else ""
                factors.append({
                    "label": (f"距离最近火堆 {rd} 步{cmp_r}" if zh else f"Nearest Rest in {rd} steps"),
                    "impact": 0.45,
                    "strength": f"{rd}步" if zh else f"{rd} steps",
                    "positive": (rrd < 0 or rd <= rrd),
                })
            fb, rfb = int(rt.get("fights_to_boss", -1)), int(ref_rt.get("fights_to_boss", -1))
            if fb >= 0:
                cmp_f = f"（对比线 {rfb} 战）" if (zh and rfb >= 0) else ""
                factors.append({
                    "label": (f"见 Boss 前最少需打 {fb} 战{cmp_f}" if zh else f"Min {fb} fights to Boss"),
                    "impact": 0.4,
                    "strength": f"{fb}战" if zh else f"{fb} fights",
                    "positive": (rfb < 0 or fb <= rfb),
                })
        elif domain == "card_reward":
            act_idx = int(obs.get("act_index", 0))
            act_num = act_idx + 1
            if cand.get("kind") == "pick":
                pct = pack.top_percentile("card_reward", act_idx, cand.get("card_name"))
                if pct is not None:
                    factors.append({
                        "label": (f"{_q(self_lbl, zh)} 在第 {act_num} 幕选牌排前 {pct}%" if zh else f"{_q(self_lbl, zh)} top {pct}% in Act {act_num}"),
                        "impact": max(0.25, 1.0 - pct / 100.0),
                        "strength": f"前{pct}%" if zh else f"Top {pct}%",
                        "positive": pct <= 50,
                    })
                copies = int(cand.get("copies_in_deck", 0))
                factors.append({
                    "label": (f"牌组里已有 {copies} 张同名牌 · 牌组共 {obs.get('deck_size', 0)} 张牌" if zh else f"{copies}x in deck · {obs.get('deck_size', 0)} cards"),
                    "impact": 0.4,
                    "strength": f"共{obs.get('deck_size', 0)}张" if zh else f"{obs.get('deck_size', 0)}",
                    "positive": copies == 0,
                })
            if ref_cand and ref_cand.get("kind") == "pick":
                rpct = pack.top_percentile("card_reward", act_idx, ref_cand.get("card_name"))
                if rpct is not None:
                    factors.append({
                        "label": (f"次选 {_q(ref_lbl, zh)} 在第 {act_num} 幕选牌排前 {rpct}%" if zh else f"#2 {_q(ref_lbl, zh)} top {rpct}%"),
                        "impact": 0.45,
                        "strength": f"前{rpct}%" if zh else f"Top {rpct}%",
                        "positive": False,
                    })
        else:
            price = int(cand.get("price", 0))
            if price > 0:
                factors.append({
                    "label": (f"售价 {price} 金（买后余 {max(0, int(obs.get('gold', 0)) - price)} 金）" if zh else f"Price {price}g"),
                    "impact": 0.5,
                    "strength": f"{price}金" if zh else f"{price}g",
                    "positive": True,
                })

        if not factors:
            factors.append({
                "label": (f"AI 给此项 {prob * 100:.0f}% 推荐概率" if zh else f"AI assigns {prob * 100:.0f}%"),
                "impact": max(0.3, prob),
                "strength": f"{prob * 100:.0f}%",
                "positive": True,
            })

        return {
            "title": (f"为什么 AI 选{_q(self_lbl, zh)}？（暂无法确定）" if zh else f"Why AI picks {_q(self_lbl, zh)}? (Uncertain)"),
            "verdict": (
                f"AI 给出 {prob * 100:.0f}%，但这一手依赖更细的牌组/遗物联动或长线规划，超出常见规律覆盖范围。"
                if zh
                else f"AI gives {prob * 100:.0f}%, likely driven by nuanced deck/relic combos beyond simple heuristics."
            ),
            "verdict_tone": "neutral",
            "premise": self._defect_detail_premise(obs, top_ev, pack, lang),
            "compare_label": ("客观局面数据对比" if zh else "Objective comparison"),
            "factors": factors[:4],
            "counter": (
                "这类局面往往涉及特定手牌/遗物配合或长线规划，可结合下方客观数据按自己对当前牌组的判断来选。"
                if zh
                else "Use the objective facts above and your own read of your deck/relics to decide."
            ),
        }

    # ------------------------------------------------------------------
    # Plan 4: Entity-anchored 1-line reasons (Map / Card / Relic & Shop)
    # ------------------------------------------------------------------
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
        boss = _boss_display(obs, lang)

        n_elite = int(rt.get("n_elite", 0))
        n_rest = int(rt.get("n_rest", 0))
        rest_dist = int(rt.get("rest_dist", -1))
        shop_dist = int(rt.get("shop_dist", -1))
        fights_boss = int(rt.get("fights_to_boss", -1))
        elites_rest = int(rt.get("elites_to_rest", 0))

        reasons: list[str] = []
        shorts: list[str] = []

        if pt == "Elite":
            if hp_frac >= eff_line:
                if zh:
                    pot_note = f"({pots}药放宽)" if pots > 0 else ""
                    reasons.append(f"血量{hp_pct}% 超出安全线{eff_pct}%{pot_note}，敢接精英滚雪球")
                    shorts.append(f"血{hp_pct}%·敢打精英")
                else:
                    reasons.append(f"HP {hp_pct}% ≥ {eff_pct}% elite line ({pots} pot), snowball relics")
                    shorts.append(f"HP {hp_pct}% Elite")
            else:
                if zh:
                    reasons.append(f"血量{hp_pct}% 低于安全线{eff_pct}%，硬接精英易掉血崩盘")
                    shorts.append(f"血{hp_pct}%<红线")
                else:
                    reasons.append(f"HP {hp_pct}% < {eff_pct}% elite line, risky fight")
                    shorts.append(f"HP {hp_pct}%<{eff_pct}%")
        elif pt == "RestSite":
            if hp_frac < 0.70:
                reasons.append(f"血量{hp_pct}%偏低，先进火堆稳血线" if zh else f"Low HP ({hp_pct}%), reach Rest to stabilize")
                shorts.append("低血进火堆" if zh else "Low HP Rest")
            else:
                reasons.append(f"血量{hp_pct}%健康，进火堆直接升级核心牌" if zh else f"Healthy ({hp_pct}%), free Smith upgrade")
                shorts.append("火堆升级" if zh else "Free Smith")
        elif pt == "Shop":
            if gold >= shop_gold:
                reasons.append(f"手握{gold}金(够进店线{shop_gold})，进店买核心遗物/删牌" if zh else f"{gold}g (≥{shop_gold}), strong shop visit")
                shorts.append(f"{gold}金进店" if zh else f"{gold}g Shop")
            else:
                reasons.append(f"只有{gold}金(低于进店线{shop_gold})，买不到好货" if zh else f"Only {gold}g (<{shop_gold}), low buying power")
                shorts.append(f"仅{gold}金偏穷" if zh else f"Low gold {gold}g")
        elif pt == "Monster":
            if obs["act_index"] == 0 and obs["act_floor"] <= 5:
                reasons.append("第1幕前5层小怪白耗血，收益不如问号/火堆" if zh else "Act 1 early combat drains HP before deck scales")
                shorts.append("前5层少打小怪" if zh else "Early fight -")
            elif hp_frac < 0.60:
                reasons.append(f"血量仅{hp_pct}%，打普通战容易继续失血" if zh else f"Low HP ({hp_pct}%), combat risks HP")
        elif pt == "Unknown":
            if hp_frac < 0.60:
                reasons.append("低血走问号随机扣血风险高" if zh else "Unknown room too volatile at low HP")
                shorts.append("低血慎走问号" if zh else "Risky ?")
            else:
                reasons.append("血量充裕没必要靠问号赌运气" if zh else "High-variance ? room")

        ref_elites = int(ref_rt.get("n_elite", -1))
        if n_elite > 0:
            if ref_elites >= 0 and n_elite > ref_elites and hp_frac >= 0.45:
                diff = n_elite - ref_elites
                reasons.append(f"此线可达{n_elite}精英（比对比线多{diff}个遗物机会）" if zh else f"{n_elite} elites ahead (+{diff} vs alt)")
                if not shorts:
                    shorts.append(f"多{diff}精英·共{n_elite}" if zh else f"+{diff} Elites")
            elif pt != "Elite" and hp_frac >= 0.50:
                reasons.append(f"后续可达{n_elite}精英/{n_rest}火堆" if zh else f"{n_elite} elites / {n_rest} rests ahead")
                if not shorts:
                    shorts.append(f"可达{n_elite}精英" if zh else f"{n_elite} Elites")
            elif ref_elites >= 0 and n_elite < ref_elites and hp_frac >= 0.56:
                reasons.append(f"后续仅{n_elite}精英（少{ref_elites - n_elite}个发育机会）" if zh else f"Only {n_elite} elites ({ref_elites - n_elite} fewer)")

        if pt != "RestSite" and rest_dist >= 0 and hp_frac < 0.65:
            ref_rd = int(ref_rt.get("rest_dist", -1))
            if rest_dist <= 2 or (ref_rd >= 0 and rest_dist < ref_rd):
                reasons.append(f"血量{hp_pct}%，{rest_dist}步内就能到火堆" if zh else f"Rest in {rest_dist} steps")
                if not shorts:
                    shorts.append(f"{rest_dist}步到火堆" if zh else f"Rest in {rest_dist}")

        ref_fb = int(ref_rt.get("fights_to_boss", -1))
        if fights_boss >= 0 and hp_frac < 0.80:
            boss_tag = f"见「{boss}」前" if (zh and boss) else ("见Boss前" if zh else f"before {boss or 'Boss'}")
            if ref_fb >= 0 and fights_boss < ref_fb:
                reasons.append(f"{boss_tag}只需{fights_boss}战（少打{ref_fb - fights_boss}战省血）" if zh else f"Only {fights_boss} fights {boss_tag}")
                if not shorts:
                    shorts.append(f"少打{ref_fb - fights_boss}战省血" if zh else f"{fights_boss} fights")
            elif ref_fb >= 0 and fights_boss > ref_fb and hp_frac < 0.65:
                reasons.append(f"{boss_tag}要顶{fights_boss}战，血线压力更大" if zh else f"{fights_boss} fights {boss_tag} (taxing)")

        if pt != "Shop" and shop_dist in (0, 1, 2) and gold >= shop_gold:
            reasons.append(f"手握{gold}金，{shop_dist}步内就有商店" if zh else f"{gold}g, Shop in {shop_dist}")
            if not shorts:
                shorts.append(f"{gold}金·近商店" if zh else f"Shop in {shop_dist}")

        if hp_frac < 0.55 and elites_rest > 0 and rest_dist > 0:
            reasons.append(f"到火堆前还要硬顶{elites_rest}个精英" if zh else f"{elites_rest} elite(s) before Rest")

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

        if cand.get("kind") == "alt":
            if cand.get("alt") == "SKIP":
                reasons: list[str] = []
                shorts: list[str] = []
                best_ev = self._best_offered_card_ev(evals)
                best_name = _cand_short_label("card_reward", best_ev["candidate"], lang) if best_ev else ""
                best_grade = pack.grade("card_reward", act_idx, best_ev["candidate"].get("card_name")) if best_ev else None
                want_skip = is_ai_top or (ev["total"] >= max(v["total"] for v in evals.values()) - 1e-9)

                early_line = getattr(pack.policy, "early_skip_line", 11)
                deck_line = int(pack.tiers.get("card_reward", {}).get("thresholds", {}).get("deck_line", 18))
                if act_idx == 0 and int(obs["act_floor"]) >= 4 and deck_size > early_line:
                    reasons.append(
                        f"第1幕第{obs['act_floor']}层牌厚已{deck_size}张(>{early_line}张控厚线)，宁缺毋滥"
                        if zh
                        else f"Act 1 F{obs['act_floor']} deck {deck_size} (>{early_line}): stay lean"
                    )
                    if want_skip:
                        shorts.append(f"牌厚{deck_size}张·跳过" if zh else f"Deck {deck_size}·Skip")
                elif deck_size >= deck_line:
                    reasons.append(
                        f"牌厚已{deck_size}张(超过{deck_line}张控厚线)，避免稀释关键抽牌"
                        if zh
                        else f"Deck {deck_size} (≥{deck_line}): avoid diluting draws"
                    )
                    if want_skip:
                        shorts.append(f"牌厚{deck_size}张·跳过" if zh else f"Deck {deck_size}·Skip")
                elif not want_skip and best_name:
                    reasons.append(
                        f"牌库才{deck_size}张远没到控厚线，且{_q(best_name, zh)}明显值得拿"
                        if zh
                        else f"Deck only {deck_size}; {_q(best_name, zh)} is clearly worth taking"
                    )
                    shorts.append(f"有{best_name}"[:10] if zh else "Strong offer")

                if best_grade in ("C", "D"):
                    reasons.append("这三张候选收益都偏低，跳过不稀释牌库" if zh else "All offers are below bar; skipping keeps draws clean")
                    if not shorts:
                        shorts.append("候选偏弱·跳过" if zh else "Weak·Skip")
                elif best_grade in ("S", "A") and not want_skip and not reasons:
                    reasons.append(f"候选里有强卡{_q(best_name, zh)}，通常不跳过" if zh else f"Strong offer {_q(best_name, zh)} available")
                    if not shorts:
                        shorts.append("候选有强卡" if zh else "Strong card up")

                if not reasons:
                    reasons.append(f"牌库{deck_size}张，本轮候选不足以提升牌组质量" if zh else f"Deck {deck_size}, offers below bar")
                if not shorts:
                    shorts.append("候选偏弱·跳过" if want_skip else f"牌厚{deck_size}张") if zh else shorts.append("Skip" if want_skip else f"Deck {deck_size}")
                return _join(reasons, limit=2), shorts[0]
            return (cand.get("alt") or ""), ""

        # Card pick
        card_name = cand.get("card_name")
        card_disp = display_name("card", card_name, lang)
        life_full, life_short, _ = pack.card_lifecycle(card_name, act_idx, lang)
        contribs = ev["contribs"]

        is_defect = pack.character == "DEFECT"
        groups = getattr(pack.policy, "groups", None) or {}
        cmeta = character_policies.CHARACTER_META.get(pack.character, {})
        syn_terms = cmeta.get("synergy_terms", {})

        frost_names, frost_cnt = _deck_group_names(obs, defect_policy.FROST, lang) if is_defect else ("", 0)
        focus_names, focus_cnt = _deck_group_names(obs, defect_policy.FOCUS, lang) if is_defect else ("", 0)
        orb_names, orb_cnt = _deck_group_names(obs, defect_policy.FROST | defect_policy.FOCUS, lang) if is_defect else ("", 0)
        tempo_grp = defect_policy.EARLY_TEMPO if is_defect else groups.get("EARLY_TEMPO", frozenset())
        draw_grp = defect_policy.DRAW if is_defect else groups.get("DRAW", frozenset())
        tempo_names, tempo_cnt = _deck_group_names(obs, tempo_grp, lang)
        draw_names, draw_cnt = _deck_group_names(obs, draw_grp, lang)
        maker_names, makers_cnt = _deck_group_names(obs, defect_policy.STATUS_MAKERS, lang) if is_defect else ("", 0)
        cost2_names, cost2_cnt = _format_card_counter(obs.get("cost2plus_cards") or {}, lang)
        copies = int(cand.get("copies_in_deck", 0))
        cost2_total = int(obs.get("cost2plus_count", cost2_cnt))

        reasons: list[str] = []
        shorts: list[str] = []
        if life_full:
            reasons.append(life_full)
            shorts.append(life_short)

        term_notes: list[tuple[float, str, str]] = []
        for tname, val in contribs.items():
            if abs(val) < 0.18:
                continue
            if tname == "upgraded" and val > 0:
                term_notes.append((abs(val), "自带升级省1次火堆" if zh else "Pre-upgraded (saves Smith)", "自带升级" if zh else "Upgraded"))
            elif tname == "duplicates" and val < 0:
                term_notes.append((
                    abs(val),
                    f"牌库已有{copies}张{_q(card_disp, zh)}，再拿易卡节奏" if zh else f"Already have {copies}x {_q(card_disp, zh)} (diminishing)",
                    f"已有{copies}张" if zh else f"{copies}x dup",
                ))
            elif tname == "frost_gap" and val > 0:
                if frost_cnt == 0:
                    msg = "目前0张产冰，先补产冰防线" if zh else "0 Frost cards yet: starts defense line"
                else:
                    msg = f"目前仅有{frost_names}({frost_cnt}张)，继续补稳产冰防线" if zh else f"Only {frost_names} ({frost_cnt}/4 Frost): shore up defense"
                term_notes.append((abs(val), msg, f"补产冰({frost_cnt}→{frost_cnt + 1})" if zh else f"Frost {frost_cnt}→{frost_cnt + 1}"))
            elif tname == "focus_engine" and val > 0:
                if frost_names:
                    msg = f"手里已有{frost_names}，补集中直接放大产冰格挡" if zh else f"Scales Focus for your {frost_names}"
                else:
                    msg = f"已有{frost_cnt}张产冰，补集中放大格挡" if zh else f"Scales Focus with {frost_cnt} Frost"
                term_notes.append((abs(val), msg, "配冰补集中" if zh else "Focus+Frost"))
            elif tname == "orb_engine" and val > 0:
                if orb_names:
                    msg = f"已有{orb_names}({orb_cnt}张球系)，配合收益直接放大" if zh else f"Pays off your {orb_names} ({orb_cnt} orb cards)"
                else:
                    msg = f"球系已成型({orb_cnt}张)，配合收益放大" if zh else f"Orb engine ({orb_cnt}) payoff"
                term_notes.append((abs(val), msg, "配球系联动" if zh else "Orb payoff"))
            elif tname == "frost_payoff" and val > 0:
                msg = (
                    f"手里已有{frost_names}，直接触发联动" if frost_names else f"已有{frost_cnt}张产冰，触发联动"
                ) if zh else f"Synergizes with your {frost_names or f'{frost_cnt} Frost'}"
                term_notes.append((abs(val), msg, "配产冰联动" if zh else "Frost syn"))
            elif tname == "damage_gap" and val > 0:
                if tempo_cnt == 0:
                    msg = "第1幕还缺前期输出，先补即战力打精英" if zh else "Act 1 needs early damage for elites"
                else:
                    msg = f"第1幕前期输出偏少（仅有{tempo_names}），补即战力" if zh else f"Light Act 1 tempo (only {tempo_names})"
                term_notes.append((abs(val), msg, "补前期输出" if zh else "A1 tempo"))
            elif tname == "block_gap" and val > 0:
                bmsg = (
                    f"当前血量{hp_pct}%偏低，补即时格挡稳血" if hp_pct < 65 else f"血量{hp_pct}%，顺手补即时格挡稳血"
                ) if zh else (f"HP {hp_pct}% low: adds immediate Block" if hp_pct < 65 else f"Adds reliable Block (HP {hp_pct}%)")
                term_notes.append((abs(val), bmsg, "低血补格挡" if (zh and hp_pct < 65) else ("补即时格挡" if zh else "Adds Block")))
            elif tname == "draw_gap" and val > 0:
                msg = (
                    f"牌库过牌偏少（仅{draw_cnt}张），补过牌防卡手" if draw_cnt > 0 else "牌库还缺过牌，补运转防鬼抽"
                ) if zh else f"Low draw ({draw_cnt} in deck): smooths hand"
                term_notes.append((abs(val), msg, "补过牌运转" if zh else "Adds Draw"))
            elif tname == "costly_curve":
                c2_ref = f"{cost2_names}等{cost2_total}张" if (zh and cost2_names and cost2_total > 1) else (f"{cost2_names}" if (zh and cost2_names) else f"{cost2_total}张")
                if val > 0:
                    msg = f"已有{c2_ref}高费牌(偏卡手)，补产费润滑费用" if zh else f"{cost2_total} high-cost cards ({cost2_names}): adds Energy"
                    term_notes.append((abs(val), msg, "高费补产费" if zh else "Adds Energy"))
                else:
                    msg = f"已有{c2_ref}高费牌，再拿高费容易卡手" if zh else f"Already {cost2_total} high-cost cards: risks clunky hand"
                    term_notes.append((abs(val), msg, "高费易卡手" if zh else "Clunky cost"))
            elif tname == "status_engine" and val > 0:
                aeonglass = "AEONGLASS_BOSS" in (obs.get("boss_name"), obs.get("second_boss_name"))
                boss_zh = display_name("encounter", "AEONGLASS_BOSS", lang)
                if aeonglass and maker_names:
                    msg = f"关底是{_q(boss_zh, zh)}且手里有{maker_names}，状态联动大赚" if zh else f"{boss_zh} Boss + {maker_names}: huge status synergy"
                    term_notes.append((abs(val), msg, f"克{boss_zh}" if zh else "Status syn"))
                elif aeonglass:
                    msg = f"本幕关底是{_q(boss_zh, zh)}(会塞状态牌)，正好克制" if zh else f"Act Boss {boss_zh} adds statuses: strong counter"
                    term_notes.append((abs(val), msg, f"克{boss_zh}" if zh else "Vs Aeonglass"))
                elif maker_names:
                    msg = f"手里有{maker_names}会造状态牌，正好触发联动" if zh else f"Synergizes with status makers {maker_names}"
                    term_notes.append((abs(val), msg, "状态牌联动" if zh else "Status syn"))
            elif tname in syn_terms and val > 0:
                m_key, m_zh, m_en, s_zh, s_en, _ = syn_terms[tname]
                m_names, m_cnt = _deck_group_names(obs, groups.get(m_key, frozenset()), lang)
                if tname.endswith("_gap"):
                    if m_cnt == 0:
                        msg = f"目前0张{m_zh}牌，先补组件搭体系" if zh else f"0 {m_en} cards yet: builds core engine"
                    else:
                        msg = f"目前仅有{m_names}({m_cnt}张)，继续补稳{m_zh}" if zh else f"Only {m_names} ({m_cnt}): shore up {m_en}"
                else:
                    if m_names:
                        msg = f"手里已有{m_names}({m_cnt}张{m_zh})，联动收益放大" if zh else f"Synergizes with your {m_names} ({m_cnt} {m_en})"
                    else:
                        msg = f"已有{m_cnt}张{m_zh}组件，联动收益放大" if zh else f"Synergizes with {m_cnt} {m_en} cards"
                term_notes.append((abs(val), msg, s_zh if zh else s_en))

        term_notes.sort(key=lambda x: -x[0])
        for _, full_t, short_t in term_notes[:2]:
            reasons.append(full_t)
            if len(shorts) < 2:
                shorts.append(short_t)

        if not reasons:
            reasons.append(f"第{act_num}幕常规抓牌评估" if zh else f"Standard Act {act_num} evaluation")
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

        if sub != "shop_relic":
            rname = cand.get("relic_name")
            r_full, r_short, _ = _relic_strength_text(pack, "ancient_event", act_idx, rname, lang)
            if r_full:
                reasons.append(r_full)
                shorts.append(r_short)
            if ev["contribs"].get("ancient_health", 0.0) > 0.25:
                reasons.append(f"血量{hp_pct}%偏低，选回复/血上限礼防暴毙" if zh else f"Low HP ({hp_pct}%): recovery gift shines")
                shorts.append("低血回复礼" if zh else "Recovery")
            if ev["contribs"].get("ancient_tempo", 0.0) > 0.25:
                reasons.append(f"牌库仅{deck_size}张，前期即战力礼收益高" if zh else f"Thin deck ({deck_size}): tempo gift pays off")
                shorts.append("薄牌即战力" if zh else "Tempo")
            if ref_ev is not None and (ev["beta"] - ref_ev["beta"]) >= 1.8:
                ref_lbl = _cand_short_label("relic", ref_ev["candidate"], lang)
                reasons.append(f"综合强度明显领先{_q(ref_lbl, zh)}" if zh else f"Clearly stronger than {_q(ref_lbl, zh)}")
            if not reasons:
                reasons.append(f"第{act_num}幕先古/遗物综合表现靠前" if is_ai_top else f"第{act_num}幕先古/遗物次选") if zh else reasons.append("Relic comparison")
            return _join(reasons, limit=2), "·".join(shorts[:2])

        price = int(cand.get("price", 0))
        if kind == "shop_relic":
            rname = cand.get("relic_name")
            r_full, r_short, _ = _relic_strength_text(pack, "shop_relic", act_idx, rname, lang)
            if r_full:
                reasons.append(r_full)
                shorts.append(r_short)
            if rname in defect_policy.ORB_RELICS_EXPLAIN and pack.character == "DEFECT":
                orb_names, orb_cnt = _deck_group_names(obs, defect_policy.FROST | defect_policy.FOCUS, lang)
                if orb_names:
                    reasons.append(f"球系核心遗物，直接强化你的{orb_names}" if zh else f"Core orb relic boosting your {orb_names}")
                else:
                    reasons.append("球系核心遗物，大幅拉高充能球上限" if zh else "Core orb-synergy relic")
                shorts.append("球系核心" if zh else "Orb relic")
            elif ev["contribs"].get("shop_synergy", 0.0) > 0.15:
                cmeta = character_policies.CHARACTER_META.get(pack.character, {})
                reasons.append(cmeta.get("relic_synergy_zh" if zh else "relic_synergy_en", "角色核心联动遗物" if zh else "Core class relic"))
                shorts.append(cmeta.get("relic_short_zh" if zh else "relic_short_en", "核心遗物" if zh else "Core relic"))
            if ev["contribs"].get("shop_defense", 0.0) > 0.25:
                reasons.append(f"血量{hp_pct}%偏低，保命减伤遗物很值" if zh else f"Low HP ({hp_pct}%): defensive relic")
                shorts.append("保命遗物" if zh else "Defense")
            if price > 0:
                p_note = f"{price}金偏贵" if (zh and price >= 240) else (f"售价{price}金" if zh else f"{price}g")
                reasons.append(p_note)
                if len(shorts) < 2:
                    shorts.append(f"{price}金" if zh else f"{price}g")
        elif kind == "shop_removal":
            curses = int(obs.get("curse_status_count", 0))
            curse_names, _ = _format_card_counter(obs.get("curse_status_cards") or {}, lang)
            basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
            if curses > 0:
                c_txt = curse_names if curse_names else (f"{curses}张诅咒" if zh else f"{curses} curses")
                reasons.append(f"删掉{c_txt}与{basics}张基础牌，{price}金很值" if zh else f"Purge {c_txt} + {basics} basics for {price}g")
                shorts.append(f"删诅咒·{price}金" if zh else f"Purge {price}g")
            else:
                reasons.append(f"精简{basics}张基础打击/防御提高抽牌质量（{price}金）" if zh else f"Trim {basics} basics for {price}g")
                shorts.append(f"删基础·{price}金" if zh else f"Trim {price}g")
        elif kind == "shop_card":
            cname = cand.get("card_name")
            cdisp = display_name("card", cname, lang)
            life_full, life_short, _ = pack.card_lifecycle(cname, act_idx, lang)
            copies = int(cand.get("copies_in_deck", 0))
            if life_full:
                reasons.append(life_full)
                shorts.append(life_short)
            if int(cand.get("upgrade_level", 0)) > 0:
                reasons.append("自带升级" if zh else "Upgraded")
            if price > 0:
                reasons.append(f"售价{price}金" if zh else f"{price}g")
                if len(shorts) < 2:
                    shorts.append(f"{price}金" if zh else f"{price}g")
            if copies > 0:
                reasons.append(f"牌库已有{copies}张{_q(cdisp, zh)}" if zh else f"{copies}x already in deck")
            elif deck_size > 22:
                reasons.append(f"牌库已{deck_size}张偏厚，花钱买普通牌慎选" if zh else f"Thick deck ({deck_size})")
        elif kind == "shop_potion":
            if hp_frac < 0.70 and int(obs.get("potion_count", 0)) < int(obs.get("potion_slots", 0)):
                reasons.append(f"血量{hp_pct}%偏低且有空药槽，买药救急（{price}金）" if zh else f"Low HP ({hp_pct}%), buy safety potion ({price}g)")
                shorts.append(f"救急药·{price}金" if zh else f"Potion {price}g")
            else:
                reasons.append(f"当前血量{hp_pct}%，花{price}金买药非必需" if zh else f"HP {hp_pct}%, potion optional ({price}g)")
                shorts.append(f"药水·{price}金" if zh else f"Pot {price}g")
        elif kind == "proceed":
            reasons.append(f"货架性价比不足，保留{gold}金等下个商店/事件" if zh else f"Save {gold}g for a better shop")
            shorts.append(f"留{gold}金离店" if zh else f"Save {gold}g")

        return _join(reasons, limit=3), "·".join(shorts[:2])

    # ------------------------------------------------------------------
    # Plan 2: Progressive Disclosure — Thinking Card Detail Payload
    # ------------------------------------------------------------------
    def _build_defect_detail(
        self,
        *,
        obs: Mapping[str, Any],
        row: int,
        ev: Mapping[str, Any],
        ref_row: int | None,
        ref_ev: Mapping[str, Any] | None,
        evals: Mapping[int, dict[str, Any]],
        ai_top_row: int,
        rule_top_row: int,
        rule_agrees: bool,
        rank_of_row: Mapping[int, int],
        prob: float,
        pack: CharacterRulePack,
        lang: str,
        top_principle: str = "",
    ) -> dict[str, Any]:
        zh = lang == "zh"
        domain = obs["domain"]
        is_ai_top = row == ai_top_row
        self_lbl = _cand_short_label(domain, ev["candidate"], lang)
        ref_lbl = _cand_short_label(domain, ref_ev["candidate"], lang) if ref_ev else ""
        ai_lbl = _cand_short_label(domain, evals[ai_top_row]["candidate"], lang) if ai_top_row in evals else self_lbl
        rule_lbl = _cand_short_label(domain, evals[rule_top_row]["candidate"], lang)
        ref_rank = rank_of_row.get(ref_row, 2) if ref_row is not None else 2

        # 1. Title & Verdict (two-layer framing: Top-level principle + Situational drivers; zero "规则" jargon)
        if is_ai_top:
            title = (
                f"为什么 AI 选{_q(self_lbl, zh)}" + (f"而不是{_q(ref_lbl, zh)}？" if ref_lbl else "？")
                if zh
                else f"Why AI picks {_q(self_lbl, zh)}" + (f" over {_q(ref_lbl, zh)}?" if ref_lbl else "?")
            )
            verdict = top_principle or (
                f"AI 推荐概率 {prob * 100:.0f}% · 综合单卡/路线基础分与本局情境排第 1"
                if zh
                else f"AI probability {prob * 100:.0f}% · leads on base value + current situation"
            )
            tone = "agree"
        else:
            title = (
                f"为什么{_q(self_lbl, zh)}排在{_q(ai_lbl, zh)}后面？"
                if zh
                else f"Why {_q(self_lbl, zh)} ranks below {_q(ai_lbl, zh)}?"
            )
            verdict = (
                f"AI 给出 {prob * 100:.0f}% · 相对 #1{_q(ai_lbl, zh)} 的主要差距拆解如下"
                if zh
                else f"AI probability {prob * 100:.0f}% · key differences vs #1 {_q(ai_lbl, zh)}"
            )
            tone = "neutral"

        # 2. Premise paragraph (underlying assumption + concrete state of THIS run)
        premise = self._defect_detail_premise(obs, ev, pack, lang)

        # 3. Exact per-term comparison factors
        if ref_ev is not None and ref_lbl:
            compare_label = (
                f"基础分 + 情境加减分拆解（对比 #{ref_rank}{_q(ref_lbl, zh)}）"
                if zh
                else f"Base + situational drivers vs #{ref_rank} {_q(ref_lbl, zh)}"
            )
        else:
            compare_label = "基础分 + 情境加减分拆解" if zh else "Base + situational drivers"
        factors = self._defect_detail_factors(obs, ev, ref_ev, pack, lang)

        # 4. Grounded "When can you override AI?" guidance
        counter = self._defect_detail_counter(
            obs=obs,
            ev=ev,
            rule_agrees=rule_agrees,
            rule_lbl=rule_lbl,
            is_ai_top=is_ai_top,
            pack=pack,
            lang=lang,
        )

        return {
            "title": title,
            "verdict": verdict,
            "verdict_tone": tone,
            "premise": premise,
            "compare_label": compare_label,
            "factors": factors,
            "counter": counter,
        }

    def _defect_detail_premise(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        pack: CharacterRulePack,
        lang: str,
    ) -> str:
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        hp_frac = float(obs.get("hp_frac") or 0.0)
        hp_pct = int(round(hp_frac * 100))
        hp, max_hp = int(obs.get("hp", 0)), int(obs.get("max_hp", 0))
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))
        act_idx = int(obs.get("act_index", 0))
        act_floor = int(obs.get("act_floor", 0))
        boss = _boss_display(obs, lang)

        is_defect = pack.character == "DEFECT"
        groups = getattr(pack.policy, "groups", None) or {}
        cmeta = character_policies.CHARACTER_META.get(pack.character, {})
        char_zh = "故障机器人" if is_defect else cmeta.get("zh", pack.character)
        char_en = "Defect" if is_defect else cmeta.get("en", pack.character)
        win_tag = "91%" if is_defect else cmeta.get("win_tag", "高胜率")
        avg_elites = "7.6" if is_defect else cmeta.get("avg_elites", "7.0")
        early_line = getattr(pack.policy, "early_skip_line", 11)
        deck_line = int(pack.tiers.get("card_reward", {}).get("thresholds", {}).get("deck_line", 18))

        if domain == "card_reward":
            boss_desc = f"，第 {act_idx + 1} 幕关底 Boss 是{_q(boss, zh)}" if boss else ""
            if is_defect:
                frost_names, frost_cnt = _deck_group_names(obs, defect_policy.FROST, lang)
                focus_names, focus_cnt = _deck_group_names(obs, defect_policy.FOCUS, lang)
                frost_desc = f"{frost_names}({frost_cnt}张)" if frost_names else "0 张"
                focus_desc = f"{focus_names}({focus_cnt}张)" if focus_names else "0 张"
                if zh:
                    if act_idx == 0 and act_floor >= 4:
                        cap_note = f"第1幕第{act_floor}层起超过 {early_line} 张牌就会提高跳过门槛，防止稀释关键抽牌。"
                    else:
                        cap_note = f"牌组超过 {deck_line} 张后会逐步提高跳过门槛，防止稀释关键抽牌。"
                    return (
                        f"91% 故障机器人主流打法靠 3–4 张产冰牌 + 集中撑起中后期防线；{cap_note}\n"
                        f"你当前牌库：产冰 {frost_desc} · 集中 {focus_desc} · 共 {deck_size} 张牌{boss_desc}。"
                    )
                return (
                    f"The 91% Defect strategy builds 3–4 Frost cards + Focus for late-game block while keeping the deck lean.\n"
                    f"Your deck now: Frost {frost_cnt} ({frost_names or 'none'}) · Focus {focus_cnt} · {deck_size} cards"
                    + (f" · Act Boss: {boss}" if boss else "")
                    + "."
                )
            g_parts = []
            for g_zh, g_en, g_key, _ in cmeta.get("gauges", ()):
                gn, gc = _deck_group_names(obs, groups.get(g_key, frozenset()), lang)
                if zh:
                    g_parts.append(f"{g_zh} {f'{gn}({gc}张)' if gn else '0 张'}")
                else:
                    g_parts.append(f"{g_en} {gc} ({gn or 'none'})")
            if zh:
                strat = cmeta.get("strategy_zh", f"{win_tag} {char_zh}注重核心构筑协同与牌库控厚")
                return (
                    f"{strat}。\n"
                    f"你当前牌库：{' · '.join(g_parts)} · 共 {deck_size} 张牌{boss_desc}。"
                )
            strat = cmeta.get("strategy_en", f"The {win_tag} {char_en} focuses on core synergies and lean deck control")
            return (
                f"{strat}.\n"
                f"Your deck now: {' · '.join(g_parts)} · {deck_size} cards"
                + (f" · Act Boss: {boss}" if boss else "")
                + "."
            )

        if domain == "map":
            pots = min(2, int(obs.get("potion_count", 0)))
            base_line = float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56))
            base_pct = int(round(base_line * 100))
            eff_pct = int(round((base_line - 0.07 * pots) * 100))
            shop_gold = int(pack.tiers.get("map", {}).get("thresholds", {}).get("shop_gold", 155))
            boss_desc = f" · 关底{_q(boss, zh)}" if boss else ""
            if zh:
                return (
                    f"{win_tag} {char_zh}场均打 {avg_elites} 个精英靠遗物滚雪球：无药血线 ≥ {base_pct}% 敢接精英，每带 1 瓶药水放宽 7%（最多 2 瓶）。\n"
                    f"你当前状态：血量 {hp}/{max_hp}({hp_pct}%) · {pots} 瓶药水 → 精英安全线 {eff_pct}% · 金币 {gold}(进店线 {shop_gold}){boss_desc}。"
                )
            return (
                f"The {win_tag} {char_en} averages {avg_elites} elites/run: takes elites at ≥{base_pct}% HP (−7% per potion, up to 2).\n"
                f"Now: HP {hp}/{max_hp} ({hp_pct}%), {pots} pot(s) → {eff_pct}% elite line · {gold}g (shop ≥{shop_gold})"
                + (f" · Boss {boss}" if boss else "")
                + "."
            )

        if sub == "shop_relic":
            curses = int(obs.get("curse_status_count", 0))
            curse_names, _ = _format_card_counter(obs.get("curse_status_cards") or {}, lang)
            basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
            if is_defect:
                _, frost_cnt = _deck_group_names(obs, defect_policy.FROST, lang)
                stat_zh = f"产冰 {frost_cnt} 张 · "
                stat_en = f"{frost_cnt} Frost · "
                focus_zh = "5 件球系核心遗物"
                focus_en = "core orb relics"
            else:
                stat_zh = ""
                stat_en = ""
                focus_zh = f"{char_zh}核心联动遗物"
                focus_en = f"core {char_en} relics"
            if zh:
                c_txt = f"诅咒 {curse_names}" if curse_names else f"诅咒 {curses} 张"
                return (
                    f"商店的核心是金币花得值不值：优先买{focus_zh}或低价删诅咒/基础牌；牌组超过 22 张慎买普通牌，不划算就留钱。\n"
                    f"你当前状态：手握 {gold} 金 · {c_txt} · 基础牌 {basics} 张 · {stat_zh}共 {deck_size} 张牌。"
                )
            return (
                f"Shop value is all about gold opportunity cost: prioritize {focus_en} and cheap curse/basic removals; leave with gold if offers are weak.\n"
                f"Now: {gold}g · {curses} curses · {basics} basics · {stat_en}deck {deck_size}."
            )

        # Ancient event / Treasure
        boss_desc = f" · 关底{_q(boss, zh)}" if boss else ""
        if zh:
            return (
                "先古/宝箱遗物 93% 取决于遗物本身在当前幕的全期强度；低血时回复/血上限礼大幅加分，牌库薄时即战力礼更吃香。\n"
                f"你当前状态：第 {act_idx + 1} 幕 · 血量 {hp}/{max_hp}({hp_pct}%) · 共 {deck_size} 张牌{boss_desc}。"
            )
        return (
            "Ancient/treasure picks follow act-specific relic strength, with bonuses for recovery at low HP and tempo in thin decks.\n"
            f"Now: Act {act_idx + 1} · HP {hp}/{max_hp} ({hp_pct}%) · deck {deck_size}"
            + (f" · Boss {boss}" if boss else "")
            + "."
        )

    def _defect_detail_factors(
        self,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        ref_ev: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> list[dict[str, Any]]:
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        act_idx = int(obs.get("act_index", 0))
        cand = ev["candidate"]
        ref_cand = ref_ev["candidate"] if ref_ev else None
        raw_items: list[tuple[float, str]] = []

        # Base / tier difference (beta + offset)
        if domain == "card_reward":
            base_diff = (ev["beta"] + ev["offset"]) - ((ref_ev["beta"] + ref_ev["offset"]) if ref_ev else 0.0)
            if abs(base_diff) >= 0.20:
                if cand.get("kind") == "pick" and (ref_cand is None or ref_cand.get("kind") == "alt"):
                    _, _, detail_life = pack.card_lifecycle(cand.get("card_name"), act_idx, lang)
                    lbl = detail_life or ("卡牌本身基础强度" if zh else "Card base strength")
                elif cand.get("kind") == "alt" and ref_cand and ref_cand.get("kind") == "pick":
                    rnm = _cand_short_label(domain, ref_cand, lang)
                    if base_diff < 0:
                        lbl = f"跳过会错失高价值卡{_q(rnm, zh)}" if zh else f"Skipping gives up strong card {_q(rnm, zh)}"
                    else:
                        lbl = f"对比牌{_q(rnm, zh)}在第 {act_idx + 1} 幕偏弱，跳过反而更好" if zh else f"{_q(rnm, zh)} is below bar; skipping wins"
                elif cand.get("kind") == "pick" and ref_cand and ref_cand.get("kind") == "pick":
                    rnm = _cand_short_label(domain, ref_cand, lang)
                    _, _, detail_life = pack.card_lifecycle(cand.get("card_name"), act_idx, lang)
                    if base_diff > 0:
                        lbl = (
                            f"基础强度领先{_q(rnm, zh)}" + (f"（{detail_life}）" if detail_life else "")
                            if zh
                            else f"Stronger base card than {_q(rnm, zh)}"
                        )
                    else:
                        lbl = (
                            f"基础强度弱于{_q(rnm, zh)}"
                            if zh
                            else f"Weaker base card than {_q(rnm, zh)}"
                        )
                else:
                    lbl = "基础强度差" if zh else "Base strength delta"
                raw_items.append((base_diff, lbl))
        elif domain == "relic":
            base_diff = (ev["beta"] + ev["offset"]) - ((ref_ev["beta"] + ref_ev["offset"]) if ref_ev else 0.0)
            if abs(base_diff) >= 0.20:
                if sub != "shop_relic":
                    _, _, rdet = _relic_strength_text(pack, "ancient_event", act_idx, cand.get("relic_name"), lang)
                    rnm = _cand_short_label(domain, ref_cand, lang) if ref_cand else ""
                    if base_diff > 0:
                        lbl = (
                            (f"遗物基础强度高于{_q(rnm, zh)}" if rnm else "遗物本身强度高") + (f"（{rdet}）" if rdet else "")
                            if zh
                            else f"Stronger base relic than {_q(rnm, zh)}"
                        )
                    else:
                        lbl = f"基础强度弱于{_q(rnm, zh)}" if zh else f"Weaker base relic than {_q(rnm, zh)}"
                else:
                    lbl = (
                        "本项货架基础优先级更高" if base_diff > 0 else "本项货架基础优先级更低"
                    ) if zh else ("Higher shop action priority" if base_diff > 0 else "Lower shop action priority")
                raw_items.append((base_diff, lbl))

        # Per-term weighted differences
        ref_contribs = ref_ev["contribs"] if ref_ev else {}
        for fn, _ in pack.policy.TERMS[domain]:
            tname = fn.__name__
            v_self = float(ev["contribs"].get(tname, 0.0))
            v_ref = float(ref_contribs.get(tname, 0.0))
            diff = v_self - v_ref
            if abs(diff) < 0.16:
                continue
            lbl = self._term_diff_label(domain, tname, diff, obs, cand, ref_cand, pack, lang)
            if lbl:
                raw_items.append((diff, lbl))

        raw_items.sort(key=lambda x: -abs(x[0]))
        top_items = raw_items[:5]

        if not top_items:
            return [{
                "label": ("两项综合评分非常接近，属于可按个人手感决定的局面" if zh else "Options are nearly tied; player preference"),
                "impact": 0.25,
                "strength": ("接近" if zh else "Close"),
                "positive": True,
            }]

        scale_max = max(2.4, max(abs(d) for d, _ in top_items))
        out: list[dict[str, Any]] = []
        for diff, lbl in top_items:
            out.append({
                "label": lbl,
                "impact": round(min(1.0, max(0.16, abs(diff) / scale_max)), 3),
                "strength": _strength_badge(diff, lang),
                "positive": bool(diff >= 0),
            })
        return out

    def _term_diff_label(
        self,
        domain: str,
        tname: str,
        diff: float,
        obs: Mapping[str, Any],
        cand: Mapping[str, Any],
        ref_cand: Mapping[str, Any] | None,
        pack: CharacterRulePack,
        lang: str,
    ) -> str:
        zh = lang == "zh"
        pos = diff >= 0
        hp_pct = int(round(float(obs.get("hp_frac") or 0.0) * 100))
        deck_size = int(obs.get("deck_size", 0))
        gold = int(obs.get("gold", 0))

        if domain == "map":
            rt = cand.get("route") or {}
            ref_rt = (ref_cand.get("route") or {}) if ref_cand else {}
            pots = min(2, int(obs.get("potion_count", 0)))
            eff_pct = int(round((float(pack.tiers.get("map", {}).get("thresholds", {}).get("elite_health", 0.56)) - 0.07 * pots) * 100))
            if tname == "elite":
                if pos:
                    return (
                        f"血量 {hp_pct}% ≥ 精英线 {eff_pct}%，立刻打精英收益大"
                        if cand.get("point_type") == "Elite"
                        else f"血量 {hp_pct}% 偏低，避开直接硬接精英更稳"
                    ) if zh else ("Healthy enough to fight Elite now" if cand.get("point_type") == "Elite" else "Avoids risky immediate Elite")
                return (
                    f"血量 {hp_pct}% < 精英线 {eff_pct}%，硬接精英风险大"
                    if cand.get("point_type") == "Elite"
                    else f"血量 {hp_pct}% 足够打精英，却放弃了立刻吃精英"
                ) if zh else ("Too low HP for immediate Elite" if cand.get("point_type") == "Elite" else "Gives up immediate Elite while healthy")
            if tname == "route_elites":
                pe, _ = _path_counts(cand)
                rpe, _ = _path_counts(ref_cand)
                if pe is not None and rpe is not None:
                    return (
                        f"本线最多可打 {pe} 个精英（对比线最多 {rpe} 个），遗物发育更多"
                        if pos
                        else f"本线最多仅 {pe} 个精英（少于对比线的 {rpe} 个）"
                    ) if zh else (f"Up to {pe} elites on path vs {rpe}" if pos else f"Fewer elites on path ({pe} vs {rpe})")
                return (
                    "此分支精英机会更多，遗物发育更快" if pos else "此分支精英机会更少"
                ) if zh else ("More elite opportunities ahead" if pos else "Fewer elite opportunities ahead")
            if tname == "rest_distance":
                rd, rrd = int(rt.get("rest_dist", -1)), int(ref_rt.get("rest_dist", -1))
                return (
                    f"离火堆更近（{rd} 步就能到），血量偏低时回血更快" if pos else f"离火堆更远（要走 {rd} 步 vs {rrd} 步）"
                ) if zh else (f"Closer to Rest ({rd} steps)" if pos else f"Further from Rest ({rd} vs {rrd})")
            if tname == "route_rests":
                _, pr = _path_counts(cand)
                _, rpr = _path_counts(ref_cand)
                if pr is not None and rpr is not None:
                    return (
                        f"本线最多可达 {pr} 个火堆（对比线 {rpr} 个），容错与升级更多"
                        if pos
                        else f"本线火堆更少（最多 {pr} vs {rpr} 个）"
                    ) if zh else (f"Up to {pr} Rest sites vs {rpr}" if pos else f"Fewer Rest sites ({pr} vs {rpr})")
                return (
                    "此分支火堆更多，容错与升级余地更大" if pos else "此分支火堆更少"
                ) if zh else ("More Rest sites ahead" if pos else "Fewer Rest sites ahead")
            if tname == "funded_shop":
                sd = int(rt.get("shop_dist", -1))
                return (
                    f"手握 {gold} 金，此线进店变现时机更好" if pos else f"手握 {gold} 金，但此线离商店更远/买不到"
                ) if zh else (f"Better shop timing with {gold}g (dist {sd})" if pos else f"Worse shop timing with {gold}g")
            if tname == "early_fight":
                return (
                    "避开第 1 幕前 5 层容易白掉血的普通怪" if pos else "第 1 幕前 5 层打普通怪容易白掉血"
                ) if zh else ("Avoids early Act 1 combat drain" if pos else "Early Act 1 combat drain")
            if tname == "unknown_room":
                return (
                    "避开高波动问号房，路线收益更稳定" if pos else "问号房波动大，不如高价值房稳定"
                ) if zh else ("Avoids high-variance ? room" if pos else "High-variance ? room penalty")
            if tname == "elite_safety":
                return (
                    "到火堆前承受的战斗/精英压力更小" if pos else "低血状态下，到火堆前硬顶精英风险高"
                ) if zh else ("Safer path to next Rest" if pos else "High elite/fight pressure before Rest")
            if tname == "boss_pressure":
                fb, rfb = int(rt.get("fights_to_boss", -1)), int(ref_rt.get("fights_to_boss", -1))
                return (
                    f"到 Boss 前只打 {fb} 战（少战省血）" if pos else f"到 Boss 前需打 {fb} 战（比对比线 {rfb} 战更耗血）"
                ) if zh else (f"Fewer fights to Boss ({fb} vs {rfb})" if pos else f"More fights to Boss ({fb} vs {rfb})")

        if domain == "card_reward":
            frost_names, frost_cnt = _deck_group_names(obs, defect_policy.FROST, lang)
            orb_names, orb_cnt = _deck_group_names(obs, defect_policy.FROST | defect_policy.FOCUS, lang)
            maker_names, _ = _deck_group_names(obs, defect_policy.STATUS_MAKERS, lang)
            cost2_names, cost2_cnt = _format_card_counter(obs.get("cost2plus_cards") or {}, lang)
            if tname == "upgraded":
                if pos:
                    return "自带升级，直接省下 1 次火堆升级机会" if zh else "Pre-upgraded (saves a Smith)"
                if cand.get("kind") == "alt":
                    return "对比牌自带升级，跳过会错失免费升级" if zh else "Skipping passes up a pre-upgraded card"
                return "对比牌自带升级，本项未升级吃亏" if zh else "Alternative is pre-upgraded"
            if tname == "duplicates":
                copies = int(cand.get("copies_in_deck", 0))
                cnm = display_name("card", cand.get("card_name"), lang)
                return (
                    "牌库不重复，避免同类卡冗余" if pos else f"牌库已有 {copies} 张{_q(cnm, zh)}，重复拿边际收益递减"
                ) if zh else ("No duplicate bloat" if pos else f"Already {copies}x {_q(cnm, zh)} in deck")
            if tname == "frost_gap":
                if pos:
                    return (
                        f"补齐产冰防线缺口（目前 {frost_cnt}/4 张）" if zh else f"Fills Frost defense gap ({frost_cnt}/4)"
                    )
                return (
                    f"对比牌能补产冰缺口（目前仅 {frost_cnt}/4 张），本项不产冰"
                    if zh
                    else f"Alternative fills Frost gap ({frost_cnt}/4)"
                )
            if tname == "focus_engine":
                return (
                    f"配合手里已有{frost_names or f'{frost_cnt}张产冰'}，集中力收益大涨"
                    if pos
                    else f"对比牌能配合{frost_names or f'{frost_cnt}张产冰'}放大格挡"
                ) if zh else ("Focus scales your Frost cards" if pos else "Alternative scales Focus with Frost")
            if tname == "orb_engine":
                return (
                    f"牌库已有{orb_names or f'{orb_cnt}张球系'}，联动收益放大"
                    if pos
                    else f"对比牌更能吃满{orb_names or f'{orb_cnt}张球系'}联动"
                ) if zh else ("Strong orb-engine payoff" if pos else "Alternative has stronger orb payoff")
            if tname == "frost_payoff":
                return (
                    f"手里已有{frost_names or f'{frost_cnt}张产冰'}，冰之长枪收益拉满"
                    if pos
                    else "对比牌能吃满产冰联动"
                ) if zh else ("Frost payoff synergy" if pos else "Alternative has Frost payoff")
            if tname == "damage_gap":
                groups = getattr(pack.policy, "groups", None) or {}
                tgrp = defect_policy.EARLY_TEMPO if pack.character == "DEFECT" else groups.get("EARLY_TEMPO", frozenset())
                tempo_cnt = defect_policy.count_group(obs, tgrp)
                return (
                    f"第1幕补前期输出（当前 {tempo_cnt}/4 张），过精英更稳"
                    if pos
                    else f"第1幕前期输出不足（{tempo_cnt}/4），对比牌更解燃眉之急"
                ) if zh else (f"Fills Act 1 tempo gap ({tempo_cnt}/4)" if pos else "Alternative fills Act 1 damage gap")
            if tname == "block_gap":
                if hp_pct < 65:
                    return (
                        f"当前血量 {hp_pct}% 偏低，即时格挡保血线" if pos else f"当前血量 {hp_pct}% 偏低，对比牌能补格挡"
                    ) if zh else (f"Low HP ({hp_pct}%): adds Block" if pos else "Alternative adds Block at low HP")
                return (
                    f"附带即时格挡，减少战斗掉血（当前血量 {hp_pct}%）" if pos else f"对比牌附带即时格挡，防守更稳"
                ) if zh else (f"Adds immediate Block (HP {hp_pct}%)" if pos else "Alternative adds immediate Block")
            if tname == "draw_gap":
                return (
                    "牌库过牌不足，拿过牌防卡手鬼抽" if pos else "对比牌能补过牌、提升牌库运转"
                ) if zh else ("Fills draw density gap" if pos else "Alternative adds needed draw")
            if tname == "costly_curve":
                c2 = int(obs.get("cost2plus_count", cost2_cnt))
                return (
                    f"牌库高费牌偏多（{cost2_names or f'{c2}张'}），此项润滑费用/不卡手"
                    if pos
                    else f"牌库已有 {c2} 张高费牌（{cost2_names or '2费+'}），再拿高费易卡手"
                ) if zh else ("Helps high-cost energy curve" if pos else f"Clunky with {c2} high-cost cards")
            if tname == "status_engine":
                aeon = "AEONGLASS_BOSS" in (obs.get("boss_name"), obs.get("second_boss_name"))
                bzh = display_name("encounter", "AEONGLASS_BOSS", lang)
                if aeon:
                    return (
                        f"关底{_q(bzh, zh)}会塞状态牌，触发大额状态收益" if pos else f"对比牌更能克制关底{_q(bzh, zh)}"
                    ) if zh else (f"Counters {bzh} statuses" if pos else f"Alternative counters {bzh}")
                return (
                    f"配合手里{maker_names}的状态牌打联动" if pos else f"对比牌能配合{maker_names}打状态联动"
                ) if zh else ("Status-maker synergy" if pos else "Alternative has status synergy")
            if tname in ("skip_thick", "early_skip"):
                if cand.get("alt") == "SKIP":
                    return (
                        f"牌组已有 {deck_size} 张牌，跳过能让你更容易抽到核心牌"
                        if pos
                        else f"牌组只有 {deck_size} 张牌还不算多，现在跳过太保守"
                    ) if zh else (f"Deck {deck_size}: skipping protects draw quality" if pos else f"Deck only {deck_size}: too early to skip")
                return (
                    f"牌组只有 {deck_size} 张牌，拿强牌比跳过更赚" if pos else f"牌组已有 {deck_size} 张牌，拿牌会稀释核心抽牌"
                ) if zh else (f"Deck {deck_size}: taking card beats skipping" if pos else f"Deck {deck_size}: bloating penalty vs Skip")
            cmeta = character_policies.CHARACTER_META.get(pack.character, {})
            syn_terms = cmeta.get("synergy_terms", {})
            if tname in syn_terms:
                groups = getattr(pack.policy, "groups", None) or {}
                m_key, m_zh, m_en, _, _, _ = syn_terms[tname]
                m_names, m_cnt = _deck_group_names(obs, groups.get(m_key, frozenset()), lang)
                if tname.endswith("_gap"):
                    return (
                        f"补齐{m_zh}组件缺口（目前 {m_cnt} 张）"
                        if pos
                        else f"对比牌能补{m_zh}缺口（目前 {m_cnt} 张）"
                    ) if zh else (f"Fills {m_en} gap ({m_cnt})" if pos else f"Alternative fills {m_en} gap ({m_cnt})")
                return (
                    f"配合手里已有{m_names or f'{m_cnt}张{m_zh}'}，联动收益放大"
                    if pos
                    else f"对比牌更能吃满{m_names or f'{m_cnt}张{m_zh}'}联动"
                ) if zh else (f"Synergizes with your {m_names or f'{m_cnt} {m_en}'}" if pos else f"Alternative has stronger {m_en} synergy")

        # Relic / Shop terms
        if tname == "shop_price":
            price = int(cand.get("price", 0))
            return (
                f"金币花销更省（售价 {price} 金）" if pos else f"售价 {price} 金偏贵，机会成本高"
            ) if zh else (f"Lower gold cost ({price}g)" if pos else f"Expensive ({price}g)")
        if tname == "shop_removal":
            curses = int(obs.get("curse_status_count", 0))
            basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
            return (
                f"删掉 {curses} 诅咒 / {basics} 张基础牌，长期提纯牌库"
                if pos
                else "对比项的删牌净化牌库性价比更高"
            ) if zh else ("High-value deck thinning/curse purge" if pos else "Card removal offers better value")
        if tname == "shop_card_bargain":
            return (
                "商店里这张牌结合价格和当前强度性价比高" if pos else "商店买这张牌性价比偏低（偏贵、重复或牌太多）"
            ) if zh else ("Strong shop card bargain" if pos else "Poor shop card value for gold")
        if tname == "shop_orb":
            return (
                "球系核心遗物，大幅强化充能球体系" if pos else "对比项是球系核心遗物"
            ) if zh else ("Core orb relic bonus" if pos else "Alternative is a core orb relic")
        if tname == "shop_synergy":
            cmeta = character_policies.CHARACTER_META.get(pack.character, {})
            rzh = cmeta.get("relic_synergy_zh", "角色核心联动遗物")
            ren = cmeta.get("relic_synergy_en", "Core class synergy relic")
            return (rzh if pos else f"对比项是{cmeta.get('relic_short_zh', '核心遗物')}") if zh else (ren if pos else "Alternative is a core class relic")
        if tname == "shop_defense":
            return (
                f"血量 {hp_pct}% 偏低，防暴毙减伤遗物加分" if pos else f"血量 {hp_pct}% 偏低，对比项保命更强"
            ) if zh else ("Defensive relic bonus at low HP" if pos else "Alternative offers better defense")
        if tname == "shop_potion":
            return (
                f"血量 {hp_pct}% 且有空药槽，买药救急" if pos else "对比项买急救药收益更高"
            ) if zh else ("Emergency potion value" if pos else "Alternative potion value")
        if tname == "ancient_health":
            return (
                f"血量 {hp_pct}% 偏低，回复/血上限赠礼大幅加分" if pos else f"血量 {hp_pct}% 偏低，对比赠礼保血更稳"
            ) if zh else ("Recovery gift bonus at low HP" if pos else "Alternative recovery gift bonus")
        if tname == "ancient_tempo":
            return (
                f"牌库仅 {deck_size} 张，前期即战力赠礼收益高" if pos else "对比赠礼前期即战力更强"
            ) if zh else ("Tempo gift bonus in thin deck" if pos else "Alternative tempo gift bonus")
        return ""

    def _defect_detail_counter(
        self,
        *,
        obs: Mapping[str, Any],
        ev: Mapping[str, Any],
        rule_agrees: bool,
        rule_lbl: str,
        is_ai_top: bool,
        pack: CharacterRulePack,
        lang: str,
    ) -> str:
        zh = lang == "zh"
        domain = obs["domain"]
        sub = obs.get("sub_domain") or domain
        cand = ev["candidate"]
        act_idx = int(obs.get("act_index", 0))

        n_rules = sum(len(v) for v in pack.policy.TERMS.values())
        if not rule_agrees:
            if zh:
                return (
                    f"这里 AI 与 {n_rules} 条规则意见相反，往往意味着牌组里存在特殊遗物/多卡配合，或是长线赌博。"
                    f"如果你想打稳健主流套路，可以采纳规则选「{rule_lbl}」；如果看重长线联动或特殊解法，可以跟 AI 走。"
                )
            return (
                f"AI and rules disagree here—often due to multi-card/relic combos outside the {n_rules} linear rules. "
                f"Pick \"{rule_lbl}\" for the safe textbook line, or follow AI if you see the combo."
            )

        if domain == "card_reward":
            if cand.get("alt") == "SKIP":
                if is_ai_top:
                    return (
                        "如果你手里正好差某张特定联动拼图、且牌库过牌很足不怕多一张牌，仍可以破例拿。"
                        if zh
                        else "Override if a candidate completes a specific combo and you have enough draw to absorb +1 card."
                    )
                return (
                    "如果你正在刻意压极简牌库（如无限流）、或本轮强牌和你的现成体系完全冲突，也可以坚持跳过。"
                    if zh
                    else "Skipping is still reasonable if you're forcing a razor-thin infinite deck or the offer clashes with your build."
                )
            cname = cand.get("card_name")
            if pack.character == "DEFECT":
                if cname in defect_policy.FROST or cname in defect_policy.FOCUS or cname in defect_policy.ORB_PAYOFF:
                    return (
                        "如果你这局已经决定走纯零费/爪击快攻、完全不打算依赖充能球防御，或者防御已严重溢出只缺爆发伤害，可以跳过或改选输出。"
                        if zh
                        else "Skip or pivot if you're fully committed to a non-orb 0-cost/Claw deck or already over-capped on block."
                    )
                if cname in defect_policy.STATUS_PAYOFF:
                    return (
                        "如果你不打算走状态牌联动、或担心牌库里眩晕/灼伤太多导致后期卡手，可以放弃这张牌。"
                        if zh
                        else "Skip if you don't want status-bloat risk in your draw pile."
                    )
                if cname in defect_policy.EARLY_TEMPO:
                    return (
                        "如果你已经有强力输出遗物或成型防御引擎、确认能轻松过本幕精英，可以跳过前期过渡输出，省下牌位。"
                        if zh
                        else "Skip this early bridge card if your relics/deck already beat this act's elites cleanly."
                    )
            else:
                cmeta = character_policies.CHARACTER_META.get(pack.character, {})
                syn_terms = cmeta.get("synergy_terms", {})
                # Pick counter-example for the strongest triggered synergy term on this card
                best_syn = max(
                    ((abs(float(ev["contribs"].get(tn, 0.0))), tn) for tn in syn_terms),
                    default=(0.0, ""),
                )
                if best_syn[0] >= 0.18 and best_syn[1] in syn_terms:
                    return syn_terms[best_syn[1]][5] if zh else "Override if your current deck is pivoting away from this synergy package."
                groups = getattr(pack.policy, "groups", None) or {}
                if cname in groups.get("EARLY_TEMPO", frozenset()):
                    return (
                        "如果你已经有强力输出遗物或成型防御引擎、确认能轻松过本幕精英，可以跳过前期过渡输出，省下牌位。"
                        if zh
                        else "Skip this early bridge card if your relics/deck already beat this act's elites cleanly."
                    )
            g0 = pack.grade("card_reward", 0, cname)
            g2 = pack.grade("card_reward", 2, cname)
            if act_idx == 0 and g0 in ("C", "D") and g2 in ("S", "A"):
                return (
                    "如果你现在血量健康、能稳过第 1 幕精英，也可以提前赌这张后期成长卡。"
                    if zh
                    else "If your HP is safe and you already beat Act 1 elites, you can speculatively pick this late scaler."
                )
            return (
                "如果当前血量紧张、下一战就是精英急需保命/爆发，而这张牌偏慢热，可以按当前存活压力优先选即时战力。"
                if zh
                else "Override if an imminent elite demands immediate block/burst and this card is too slow right now."
            )

        if domain == "map":
            pt = cand.get("point_type")
            if pt == "Elite":
                return (
                    "如果你牌组目前缺少前期爆发输出、打当前幕精英容易大出血，即使血量达标也可以主动绕开。"
                    if zh
                    else "Avoid the Elite anyway if your deck lacks upfront damage for this act's elites."
                )
            if pt in ("RestSite", "Monster", "Unknown"):
                if is_ai_top:
                    return (
                        "如果你手里有强力爆发药水或已成型核心 Combo，觉得稳吃精英不掉血，可以更激进地冲精英线。"
                        if zh
                        else "If strong potions or a finished combo let you crush elites safely, you can route more aggressively."
                    )
                return (
                    "如果你觉得自己当前输出不够、接精英容易大出血，主动改走这条偏稳的路线避战完全合理。"
                    if zh
                    else "Taking this safer branch is totally reasonable if your deck lacks burst for elites right now."
                )
            return (
                "如果下几层马上还有更顺路的商店/火堆，或你想刻意保留金币给事件，可以按全局路线灵活微调。"
                if zh
                else "Adjust freely if a later shop/rest fits your gold or upgrade plan better."
            )

        if sub == "shop_relic":
            return (
                "商店最考验多步全局规划——如果你后面几层马上还要进店、或正为特定关键遗物攒钱，可以按自己节奏花钱或留钱。"
                if zh
                else "Shops involve multi-floor gold planning; override if you're saving for an upcoming shop/event or chasing a specific synergy."
            )

        return (
            "先古赠礼强绑定你这局想玩的最终流派；如果你特别擅长某件次选遗物的特定套路，完全可以按自己手感选。"
            if zh
            else "Ancient gifts shape your whole run; feel free to pick an alternative you play especially well."
        )

    @staticmethod
    def _best_offered_card_ev(evals: Mapping[int, dict[str, Any]]) -> dict[str, Any] | None:
        best: dict[str, Any] | None = None
        for ev in evals.values():
            if ev["candidate"].get("kind") == "pick":
                if best is None or ev["total"] > best["total"]:
                    best = ev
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
        sub = obs.get("sub_domain") or domain
        by_row = {int(a["row"]): a for a in actions}
        hp_pct = int(round(float(obs.get("hp_frac") or 0.0) * 100))
        gold = int(obs.get("gold", 0))
        deck_size = int(obs.get("deck_size", 0))
        pots = int(obs.get("potion_count", 0))
        cost2 = int(obs.get("cost2plus_count", 0))
        basics = int(obs.get("basic_strike_count", 0)) + int(obs.get("basic_defend_count", 0))
        boss = _boss_display(obs, lang)

        if domain == "map":
            premise = f"当前状态：血量 {hp_pct}%（{pots}瓶药）· 金币 {gold}" + (f" · 关底 Boss「{boss}」" if (zh and boss) else "") if zh else f"State: HP {hp_pct}% ({pots} pot) · Gold {gold}"
        elif domain == "card_reward":
            premise = f"当前牌组：共 {deck_size} 张牌 · 高费牌(2费以上) {cost2}张 · 血量 {hp_pct}%" if zh else f"Deck: {deck_size} cards · 2+ cost: {cost2} · HP {hp_pct}%"
        elif sub == "shop_relic":
            premise = f"当前资源：金币 {gold} · 基础打击/防御 {basics}张 · 共 {deck_size} 张牌" if zh else f"Shop: Gold {gold} · Basics {basics} · {deck_size} cards"
        else:
            premise = f"当前状态：血量 {hp_pct}% · 共 {deck_size} 张牌 · 金币 {gold}" if zh else f"State: HP {hp_pct}% · {deck_size} cards · Gold {gold}"

        for cand in obs.get("candidates", ()):
            row = int(cand["action_idx"])
            item = by_row.get(row)
            if item is None or item.get("banned"):
                continue
            parts: list[str] = []
            short = ""
            factors: list[dict[str, Any]] = []
            if domain == "map":
                rt = cand.get("route") or {}
                pe, pr = _path_counts(cand)
                rd, sd = int(rt.get("rest_dist", -1)), int(rt.get("shop_dist", -1))
                if pe is not None:
                    parts.append(f"最多打{pe}精英/{pr}火堆" if zh else f"Max {pe} elites / {pr} rests")
                    factors.append({"label": (f"本线最多可打 {pe} 个精英、{pr} 个火堆" if zh else f"Up to {pe} elites & {pr} rests on path"), "impact": min(1.0, max(0.25, (pe + pr) / 6.0)), "strength": (f"{pe}精/{pr}火" if zh else f"{pe}E/{pr}R"), "positive": True})
                    short = f"最多{pe}精英" if (zh and pe > 0) else (f"{pe}E/{pr}R" if not zh else "")
                if rt:
                    if rd >= 0 and hp_pct < 65:
                        parts.append(f"{rd}步到火堆" if zh else f"Rest in {rd}")
                        factors.append({"label": (f"血量 {hp_pct}% 偏低，{rd} 步可达火堆" if zh else f"Low HP ({hp_pct}%), Rest in {rd}"), "impact": 0.6, "strength": (f"{rd}步" if zh else f"{rd} steps"), "positive": rd <= 2})
                    if sd in (0, 1, 2) and gold >= 180:
                        parts.append(f"{gold}金·{sd}步商店" if zh else f"{gold}g · Shop in {sd}")
                        factors.append({"label": (f"手握 {gold} 金，{sd} 步内有商店" if zh else f"{gold}g, Shop in {sd}"), "impact": 0.55, "strength": (f"{gold}金" if zh else f"{gold}g"), "positive": True})
            elif domain == "card_reward":
                if cand.get("kind") == "pick":
                    if int(cand.get("upgrade_level", 0)) > 0:
                        parts.append("自带升级省火堆" if zh else "Pre-upgraded")
                        factors.append({"label": ("自带升级，省下 1 次火堆升级" if zh else "Pre-upgraded (saves Smith)"), "impact": 0.65, "strength": ("加分" if zh else "Bonus"), "positive": True})
                    copies = int(cand.get("copies_in_deck", 0))
                    if copies > 0:
                        cnm = display_name("card", cand.get("card_name"), lang)
                        parts.append(f"牌库已有{copies}张{_q(cnm, zh)}" if zh else f"{copies}x already in deck")
                        factors.append({"label": (f"牌库已有 {copies} 张{_q(cnm, zh)}" if zh else f"Already {copies}x in deck"), "impact": 0.45, "strength": (f"已有{copies}张" if zh else f"{copies}x"), "positive": False})
                    parts.append(f"牌组共 {deck_size} 张牌" if zh else f"Deck {deck_size}")
                    short = "自带升级" if int(cand.get("upgrade_level", 0)) > 0 else (f"已有{copies}张" if copies > 0 else "")
                elif cand.get("alt") == "SKIP":
                    parts.append(f"牌组已有 {deck_size} 张牌，跳过防抽不到核心牌" if zh else f"Deck {deck_size}, keep deck lean")
                    factors.append({"label": (f"牌组已有 {deck_size} 张牌，跳过不稀释核心抽牌" if zh else f"Deck {deck_size}: keeps draw quality"), "impact": 0.5, "strength": (f"共{deck_size}张" if zh else f"{deck_size}"), "positive": True})
                    short = f"已有{deck_size}张" if zh else f"Deck {deck_size}"
            elif sub == "shop_relic":
                price = int(cand.get("price", 0))
                if cand.get("kind") == "proceed":
                    parts.append(f"保留{gold}金" if zh else f"Keep {gold}g")
                    short = f"留{gold}金" if zh else f"Save {gold}g"
                elif price > 0:
                    parts.append(f"售价{price}金(余{max(0, gold - price)}金)" if zh else f"{price}g ({max(0, gold - price)}g left)")
                    factors.append({"label": (f"售价 {price} 金，买后剩 {max(0, gold - price)} 金" if zh else f"Costs {price}g ({max(0, gold - price)}g left)"), "impact": min(1.0, price / 300.0), "strength": (f"{price}金" if zh else f"{price}g"), "positive": price <= 160})
                    short = f"{price}金" if zh else f"{price}g"
            item["reason"] = _join(parts, limit=2)
            item["reason_short"] = short
            lbl = _cand_short_label(domain, cand, lang)
            p_pct = int(round(float(item.get("prob", 0.0)) * 100))
            if not factors:
                factors.append({"label": (f"神经网络给此项 {p_pct}% 推荐概率" if zh else f"AI assigns {p_pct}% probability"), "impact": max(0.2, float(item.get("prob", 0.0))), "strength": f"{p_pct}%", "positive": p_pct >= 50})
            item["detail"] = {
                "title": (f"局面参考：{_q(lbl, zh)}" if zh else f"Context for {_q(lbl, zh)}"),
                "verdict": (f"AI 推荐概率 {p_pct}%（当前角色专属规则包待补齐，仅展示客观局势）" if zh else f"AI prob {p_pct}% (character rule pack pending; objective cues only)"),
                "verdict_tone": "neutral",
                "premise": (f"当前实时局势：{premise}。" if zh else f"Current state: {premise}."),
                "compare_label": ("实时客观要素" if zh else "Objective facts"),
                "factors": factors[:4],
                "counter": ("该角色专属局外规则尚未蒸馏，建议结合自身流派与 AI 概率分布综合判断。" if zh else "Character-specific rules are not yet distilled; weigh AI probabilities with your build."),
            }

        conf = self._confidence_note(unbanned, lang)
        if conf:
            top = unbanned[0]
            top["reason"] = _join([top["reason"], conf[0]], limit=3)
            if not top["reason_short"]:
                top["reason_short"] = conf[1]

        return {
            "domain": sub,
            "source": "generic",
            "rule_agrees": None,
            "rule_top_row": None,
            "premise": premise,
            "summary": ("通用局势参考（当前角色专属规则包待补齐）" if zh else "Objective cues (character rule pack pending)"),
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
        premise = f"血量 {st['hp']}/{st['max_hp']}({hp_pct}%) · 未升级牌约 {unupg}张" if zh else f"HP {st['hp']}/{st['max_hp']} ({hp_pct}%) · ~{unupg} unupgraded"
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
                            by_row[row]["reason"] = f"血量仅{st['hp']}/{st['max_hp']}({hp_pct}%)，血线偏低宜先回血" if zh else f"Low HP {st['hp']}/{st['max_hp']} ({hp_pct}%)"
                            by_row[row]["reason_short"] = f"低血{hp_pct}%回复" if zh else f"Heal ({hp_pct}%)"
                        else:
                            by_row[row]["reason"] = f"当前血量{st['hp']}/{st['max_hp']}({hp_pct}%)" if zh else f"HP {st['hp']}/{st['max_hp']} ({hp_pct}%)"
                    elif "SMITH" in key or "UPGRADE" in key:
                        by_row[row]["reason"] = f"血量{hp_pct}% · 牌库约{unupg}张未升级可强化" if zh else f"HP {hp_pct}% · ~{unupg} unupgraded"
                        by_row[row]["reason_short"] = f"血{hp_pct}%·升级" if zh else "Smith"
        conf = self._confidence_note(unbanned, lang)
        if conf:
            unbanned[0]["reason"] = _join([unbanned[0]["reason"], conf[0]], limit=2)
        return {"domain": "rest", "source": "generic", "rule_agrees": None, "rule_top_row": None, "premise": premise, "summary": ""}

    def _explain_confidence_only(
        self,
        frame: Frame,
        unbanned: list[dict[str, Any]],
        lang: str,
    ) -> dict[str, Any]:
        conf = self._confidence_note(unbanned, lang)
        if conf:
            unbanned[0]["reason"] = conf[0]
            if not frame.gvals[G.IN_COMBAT]:
                unbanned[0]["reason_short"] = conf[1]
        return {
            "domain": Kind(int(frame.gvals[G.KIND])).name.lower(),
            "source": "confidence",
            "rule_agrees": None,
            "rule_top_row": None,
            "premise": "",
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
