"""Automated tests for SpireAdvisor DecisionExplainer and DEFECT PPL-TSC rule pack."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_DIR = _SERVER_DIR.parent
_TESTS_DIR = Path(__file__).resolve().parent
for p in (str(_SERVER_DIR), str(_TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from explainer import DecisionExplainer
from rules import defect_policy, load_character_pack
from spire import schema as S
from spire.proto import parse_frame
from spire.vocab import Catalog, Vocab
from test_server import _pack_obs_frame


class ExplainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        vocab_dir = _REPO_DIR / "vocab"
        cls.vocab = Vocab.load(vocab_dir / "vocab.json")
        cls.catalog = Catalog.load(vocab_dir / "catalog.json", cls.vocab)
        cls.explainer = DecisionExplainer(cls.vocab, cls.catalog)
        cls.defect_cid = cls.vocab.id("character", "DEFECT")
        cls.silent_cid = cls.vocab.id("character", "SILENT")

    def _make_actions(self, rows_probs: list[tuple[int, float, float]]) -> list[dict]:
        z_max = max(z for _, _, z in rows_probs)
        return [
            {"row": r, "prob": p, "logit": z, "delta_logit": z - z_max, "banned": False}
            for r, p, z in rows_probs
        ]

    def test_all_six_character_packs_score_parity_against_blind300_cases(self) -> None:
        """Exact numeric parity between bundled policies and locked Blind300 cases for all 6 characters."""
        chars = ("DEFECT", "SILENT", "IRONCLAD", "REGENT", "NECROBINDER", "FOOL")
        tested_chars = 0
        total_checked = 0
        for ch in chars:
            report_path = _REPO_DIR.parent / f"experiments/ooc-rules/{ch.lower()}/phase3_blind_report.json"
            if not report_path.is_file():
                continue
            pack = load_character_pack(ch)
            self.assertIsNotNone(pack, f"Missing rule pack for {ch}")
            assert pack is not None
            report = json.loads(report_path.read_text(encoding="utf-8"))
            checked = 0
            for gname, gdata in report["part_b"]["groups"].items():
                for case in gdata.get("high_gap_disagreements", ()):
                    obs = case["observation"]
                    domain = obs["domain"]
                    evals = pack.policy.evaluate(domain, obs, pack.tiers)
                    best_idx = max(evals, key=lambda i: (evals[i]["total"], -i))
                    self.assertEqual(best_idx, case["rule_choice"], f"{ch} {gname} rule_choice mismatch")
                    for idx_s, expected in case["rule_scores"].items():
                        idx = int(idx_s)
                        self.assertIn(idx, evals)
                        self.assertAlmostEqual(evals[idx]["total"], float(expected), places=5)
                        checked += 1
            self.assertGreaterEqual(checked, 100, f"Too few candidates checked for {ch}")
            tested_chars += 1
            total_checked += checked
        if tested_chars == 0:
            self.skipTest("Blind300 reports not present in workspace")
        self.assertEqual(tested_chars, 6)
        self.assertGreaterEqual(total_checked, 900)

    def test_five_new_characters_explanations_and_thinking_cards(self) -> None:
        """All 5 newly distilled characters emit premise bars, entity-anchored reasons, and thinking cards."""
        alt_skip = self.vocab.id("card_reward_alt", "SKIP")
        cases = [
            ("SILENT", "NOXIOUS_FUMES", "ACCELERANT", "STRIKE_SILENT", "上毒"),
            ("IRONCLAD", "FEEL_NO_PAIN", "CORRUPTION", "STRIKE_IRONCLAD", "烧牌"),
            ("REGENT", "MANIFEST_AUTHORITY", "ARSENAL", "STRIKE_REGENT", "造牌"),
            ("NECROBINDER", "DEMESNE", "LETHALITY", "STRIKE_NECROBINDER", "虚无"),
            ("FOOL", "BLOSSOM_SHOT", "QUIVER", "STRIKE_FOOL", "射击"),
        ]
        for ch, deck_card, offer_card, strike_card, expected_gauge in cases:
            cid = self.vocab.id("character", ch)
            d_id = self.vocab.id("card", deck_card)
            o_id = self.vocab.id("card", offer_card)
            s_id = self.vocab.id("card", strike_card)
            cards = [
                (int(S.Zone.DECK), 0, 2, d_id, 0),
                (int(S.Zone.DECK), 1, 8, s_id, 0),
                (int(S.Zone.OFFER), 0, 1, o_id, 1),
                (int(S.Zone.OFFER), 1, 1, s_id, 0),
            ]
            raw = _pack_obs_frame(
                vocab_hash=self.vocab.hash,
                catalog_hash=self.catalog.hash,
                kind=int(S.Kind.CARD_REWARD),
                in_combat=False,
                floor=5,
                seats=[(0, cid, 10)],
                cards=cards,
                options=[(int(S.OptionKind.CARD_REWARD_ALT), 0, alt_skip)],
                actions=[
                    (int(S.Verb.PICK_OFFER_CARD), 2, int(S.Table.CARDS)),
                    (int(S.Verb.PICK_OFFER_CARD), 3, int(S.Table.CARDS)),
                    (int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS)),
                ],
            )
            frame = parse_frame(raw)
            acts = self._make_actions([(0, 0.86, 3.1), (2, 0.10, 0.8), (1, 0.04, -0.5)])
            meta = self.explainer.explain(frame, acts, frame_char=ch, lang="zh")
            self.assertEqual(meta["source"], f"{ch.lower()}_rules")
            self.assertIn(expected_gauge, meta["premise"])
            self.assertIn("当前牌组", meta["premise"])
            self.assertNotIn("牌厚", meta["premise"])
            self.assertTrue(acts[0]["reason"], f"{ch} empty reason")
            for bad in ("logit", "beta", "ablation", "A级", "S级", "B级", "C级", "D级", "规则", "牌厚", "本幕"):
                self.assertNotIn(bad.lower(), acts[0]["reason"].lower())
                self.assertNotIn(bad.lower(), meta["summary"].lower())
            det = acts[0]["detail"]
            self.assertIsNotNone(det, f"{ch} missing detail")
            self.assertGreaterEqual(len(det["factors"]), 1)
            self.assertTrue(len(det["counter"]) > 8)

    def test_defect_card_reward_agreement_and_disagreement(self) -> None:
        glacier_id = self.vocab.id("card", "GLACIER")
        strike_id = self.vocab.id("card", "STRIKE_DEFECT")
        alt_skip = self.vocab.id("card_reward_alt", "SKIP")
        # Cards table: 10 deck cards + 2 offer cards
        cards = [(int(S.Zone.DECK), i, 1, strike_id, 0) for i in range(10)]
        cards.append((int(S.Zone.OFFER), 0, 1, glacier_id, 1))  # row 10: Glacier+
        cards.append((int(S.Zone.OFFER), 1, 1, strike_id, 0))   # row 11: Strike
        options = [(int(S.OptionKind.CARD_REWARD_ALT), 0, alt_skip)]
        raw = _pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.CARD_REWARD),
            in_combat=False,
            floor=3,
            seats=[(0, self.defect_cid, 10)],
            cards=cards,
            options=options,
            actions=[
                (int(S.Verb.PICK_OFFER_CARD), 10, int(S.Table.CARDS)),
                (int(S.Verb.PICK_OFFER_CARD), 11, int(S.Table.CARDS)),
                (int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS)),
            ],
        )
        # Patch seat HP/MaxHP/DeckCount
        frame = parse_frame(raw)
        buf = bytearray(raw)
        # Verify with mutable rebuild via numpy view copy
        # Easier: test agreement (AI picks Glacier+ = row 0)
        acts_agree = self._make_actions([(0, 0.85, 3.0), (2, 0.10, 0.9), (1, 0.05, 0.2)])
        meta = self.explainer.explain(frame, acts_agree, frame_char="DEFECT", lang="zh")
        self.assertEqual(meta["source"], "defect_rules")
        self.assertTrue(meta["rule_agrees"])
        # Layer 1 (Top-level strength/plan) in summary, zero jargon
        self.assertIn("整体强度", meta["summary"])
        self.assertNotIn("规则", meta["summary"])
        self.assertNotIn("本幕", meta["summary"])
        # Plan 1: Plain-spoken deck status bar (no "牌厚" or "前提")
        self.assertIn("当前牌组", meta["premise"])
        self.assertIn("产冰", meta["premise"])
        self.assertIn("集中", meta["premise"])
        self.assertNotIn("牌厚", meta["premise"])
        # Layer 2 (Natural positive reasons on #1; #2 has no screen capsule)
        self.assertTrue(acts_agree[0]["rule_top"])
        self.assertIn("具体原因", acts_agree[0]["reason"])
        self.assertIn("升级", acts_agree[0]["reason"])
        self.assertIn("产冰", acts_agree[0]["reason"])
        self.assertTrue(0 < len(acts_agree[0]["reason_short"]) <= 10)
        self.assertEqual(acts_agree[1]["reason_short"], "")
        self.assertEqual(acts_agree[2]["reason_short"], "")
        # De-jargoned: no abstract letter tiers, ML terms, internal "规则", "牌厚", or "本幕"
        for bad in ("logit", "beta", "ablation", "A级", "S级", "B级", "C级", "D级", "规则", "牌厚", "本幕"):
            self.assertNotIn(bad.lower(), acts_agree[0]["reason"].lower())
        # Plan 2: Thinking card detail present & structured
        det = acts_agree[0]["detail"]
        self.assertIsNotNone(det)
        self.assertEqual(det["verdict_tone"], "agree")
        self.assertIn("冰川", det["title"])
        self.assertIn("产冰", det["premise"])
        self.assertGreaterEqual(len(det["factors"]), 2)
        self.assertTrue(all(0.0 < f["impact"] <= 1.0 for f in det["factors"]))
        self.assertTrue(len(det["counter"]) > 10)
        self.assertNotIn("规则", det["verdict"])

        # Uncertain mode (AI picks Skip = row 2 while underlying model prefers Glacier+ = row 0):
        # Stay honestly quiet — zero "规则", zero contradictory tags, empty screen badges
        acts_dis = self._make_actions([(2, 0.72, 2.0), (0, 0.25, 0.9), (1, 0.03, -1.0)])
        meta_dis = self.explainer.explain(frame, acts_dis, frame_char="DEFECT", lang="zh")
        self.assertIsNone(meta_dis["rule_agrees"])
        self.assertIsNone(meta_dis["rule_top_row"])
        self.assertIn("暂不确定", meta_dis["summary"])
        self.assertNotIn("规则", meta_dis["summary"])
        self.assertNotIn("分歧", meta_dis["summary"])
        for a in acts_dis:
            self.assertEqual(a["reason"], "")
            self.assertEqual(a["reason_short"], "")
            self.assertFalse(a["rule_top"])
        self.assertIsNotNone(acts_dis[0]["detail"])
        self.assertEqual(acts_dis[0]["detail"]["verdict_tone"], "neutral")
        self.assertNotIn("规则", acts_dis[0]["detail"]["verdict"])
        self.assertIsNone(acts_dis[1]["detail"])

        # English mode
        acts_en = self._make_actions([(0, 0.85, 3.0), (2, 0.10, 0.9), (1, 0.05, 0.2)])
        meta_en = self.explainer.explain(frame, acts_en, frame_char="DEFECT", lang="en")
        self.assertIn("card strength", meta_en["summary"].lower())
        self.assertIn("Frost", meta_en["premise"])
        self.assertIn("Frost", acts_en[0]["reason"])
        self.assertIsNotNone(acts_en[0]["detail"])

    def test_defect_entity_anchored_synergy_and_boss(self) -> None:
        """Plan 4: Explanations explicitly name actual deck cards & Act boss."""
        glacier_id = self.vocab.id("card", "GLACIER")
        cold_snap_id = self.vocab.id("card", "COLD_SNAP")
        defrag_id = self.vocab.id("card", "DEFRAGMENT")
        turbo_id = self.vocab.id("card", "TURBO")
        flak_id = self.vocab.id("card", "FLAK_CANNON")
        strike_id = self.vocab.id("card", "STRIKE_DEFECT")
        alt_skip = self.vocab.id("card_reward_alt", "SKIP")

        cards = [
            (int(S.Zone.DECK), 0, 2, glacier_id, 0),
            (int(S.Zone.DECK), 1, 1, cold_snap_id, 0),
            (int(S.Zone.DECK), 2, 1, turbo_id, 0),
            (int(S.Zone.DECK), 3, 6, strike_id, 0),
            (int(S.Zone.OFFER), 0, 1, defrag_id, 0),  # row 4
            (int(S.Zone.OFFER), 1, 1, flak_id, 0),    # row 5
        ]
        options = [(int(S.OptionKind.CARD_REWARD_ALT), 0, alt_skip)]
        raw = _pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.CARD_REWARD),
            in_combat=False,
            floor=6,
            seats=[(0, self.defect_cid, 10)],
            cards=cards,
            options=options,
            actions=[
                (int(S.Verb.PICK_OFFER_CARD), 4, int(S.Table.CARDS)),
                (int(S.Verb.PICK_OFFER_CARD), 5, int(S.Table.CARDS)),
                (int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS)),
            ],
        )
        frame = parse_frame(raw)
        acts = self._make_actions([(0, 0.70, 2.5), (1, 0.25, 1.4), (2, 0.05, 0.0)])
        meta = self.explainer.explain(frame, acts, frame_char="DEFECT", lang="zh")
        # Defragment (#1) should explicitly reference the player's Frost cards in deck ("冰川")
        self.assertIn("冰川", acts[0]["reason"])
        self.assertIn("冰川", acts[0]["detail"]["premise"])
        # Premise dashboard should show 3 Frost cards in plain Chinese
        self.assertIn("产冰牌 3张", meta["premise"])
        # #2 should NOT clutter the screen with a badge
        self.assertEqual(acts[1]["reason_short"], "")

    def test_defect_map_bfs_fallback_and_hp_thresholds(self) -> None:
        """Map explanation works even without Table.ROUTE via BFS fallback."""
        pt_elite = self.vocab.id("enum:MapPointType", "Elite")
        pt_rest = self.vocab.id("enum:MapPointType", "RestSite")
        pt_unknown = self.vocab.id("enum:MapPointType", "Unknown")

        # Build a minimal frame with 3 map nodes (0=Elite, 1=Unknown, 2=RestSite) and edges 0->2, 1->2
        raw = _pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.MAP),
            in_combat=False,
            floor=6,
            seats=[(0, self.defect_cid, 12)],
            map_nodes=3,
            actions=[(int(S.Verb.TRAVEL), 0), (int(S.Verb.TRAVEL), 1)],
        )
        # Patch map nodes & seat HP cleanly in writable buffer
        buf = bytearray(raw)
        f_view = parse_frame(raw)
        import struct

        def table_slice(tid: int):
            # directory columns: (table_id, offset_bytes, rows, cols, fnv_hash) -> check proto.py
            d = f_view.directory[tid]
            return int(d[2]), int(d[0]), int(d[1])

        # Wait: let's inspect exact offset from numpy array base pointer!
        base_ptr = memoryview(raw)
        s_tab = f_view.table(S.Table.SEATS)
        m_tab = f_view.table(S.Table.MAP_NODES)
        s_off = s_tab.__array_interface__["data"][0] - np.frombuffer(raw, dtype=np.uint8).__array_interface__["data"][0]
        m_off = m_tab.__array_interface__["data"][0] - np.frombuffer(raw, dtype=np.uint8).__array_interface__["data"][0]
        s_cols = s_tab.shape[1]
        m_cols = m_tab.shape[1]

        # Set HP=65, MAX_HP=75 (87% HP -> above 56% elite line!)
        struct.pack_into("<i", buf, s_off + int(S.SeatCol.HP) * 4, 65)
        struct.pack_into("<i", buf, s_off + int(S.SeatCol.MAX_HP) * 4, 75)
        struct.pack_into("<i", buf, s_off + int(S.SeatCol.GOLD) * 4, 210)

        for idx, (row_i, col_i, pt) in enumerate([(1, 0, pt_elite), (1, 1, pt_unknown), (2, 0, pt_rest)]):
            base = m_off + idx * m_cols * 4
            struct.pack_into("<i", buf, base + int(S.MapNodeCol.ROW) * 4, row_i)
            struct.pack_into("<i", buf, base + int(S.MapNodeCol.COL) * 4, col_i)
            struct.pack_into("<i", buf, base + int(S.MapNodeCol.POINT_TYPE) * 4, pt)

        # Recompute FNV hash in directory for patched tables so parse_frame validates cleanly
        from spire.proto import fnv1a32
        for tid, off_b, rows_n, cols_n in (
            (int(S.Table.SEATS), s_off, s_tab.shape[0], s_cols),
            (int(S.Table.MAP_NODES), m_off, m_tab.shape[0], m_cols),
        ):
            nbytes = rows_n * cols_n * 4
            h = fnv1a32(bytes(buf[off_b : off_b + nbytes]))
            if h >= 0x80000000:
                h -= 0x100000000
            dir_entry = S.DIR_OFFSET + tid * S.DIR_STRIDE * S.WORD
            struct.pack_into("<i", buf, dir_entry + 4 * 4, h)

        frame = parse_frame(bytes(buf))
        self.assertIsNone(frame.route)
        acts = self._make_actions([(0, 0.88, 2.5), (1, 0.12, 0.5)])
        meta = self.explainer.explain(frame, acts, frame_char="DEFECT", lang="zh")
        self.assertEqual(meta["source"], "defect_rules")
        self.assertTrue(meta["rule_agrees"])
        self.assertIn("87%", meta["premise"])
        self.assertIn("当前状态", meta["premise"])
        self.assertIn("够打精英", meta["premise"])
        self.assertIn("走图思路", meta["summary"])
        self.assertNotIn("规则", meta["summary"])
        self.assertIn("87%", acts[0]["reason"])
        self.assertIn("精英", acts[0]["reason"])
        self.assertEqual(acts[1]["reason_short"], "")
        self.assertIsNotNone(acts[0]["detail"])
        self.assertGreaterEqual(len(acts[0]["detail"]["factors"]), 1)
        self.assertIn("精英", acts[0]["detail"]["counter"])

    def test_single_path_max_elites_dp_never_inflates_subgraph(self) -> None:
        """Diamond DAG with 3 elites across two branches must report max 2 elites per single path."""
        pt_elite = self.vocab.id("enum:MapPointType", "Elite")
        pt_rest = self.vocab.id("enum:MapPointType", "RestSite")
        pt_monster = self.vocab.id("enum:MapPointType", "Monster")

        # 5 nodes: 0(Monster,r1) -> 1(Elite,r2), 2(Elite,r2) -> 3(Elite,r3) -> 4(Rest,r4)
        # Subgraph from node 0 contains 3 distinct elites (1, 2, 3),
        # but ANY single path from 0 visits at most 2 elites (0->1->3->4 or 0->2->3->4)!
        class _DummyFrame:
            def __init__(self) -> None:
                self._nodes = np.zeros((5, max(int(c) for c in S.MapNodeCol) + 1), dtype=np.int32)
                for i, (r, c, pt) in enumerate([
                    (1, 0, pt_monster),
                    (2, 0, pt_elite),
                    (2, 1, pt_elite),
                    (3, 0, pt_elite),
                    (4, 0, pt_rest),
                ]):
                    self._nodes[i, int(S.MapNodeCol.ROW)] = r
                    self._nodes[i, int(S.MapNodeCol.COL)] = c
                    self._nodes[i, int(S.MapNodeCol.POINT_TYPE)] = pt
                self._edges = np.array([[0, 1], [0, 2], [1, 3], [2, 3], [3, 4]], dtype=np.int32)

            def table(self, t):
                if t == S.Table.MAP_NODES:
                    return self._nodes
                if t == S.Table.MAP_EDGES:
                    return self._edges
                return np.zeros((0, 0), dtype=np.int32)

        df = _DummyFrame()
        routes = self.explainer.extractor._compute_route_fallback(df)
        pmax = self.explainer.extractor._compute_single_path_max(df)
        # Subgraph count stays 3 (for calibrated rule math parity)
        self.assertEqual(routes[0]["n_elite"], 3)
        # Single-path display max is strictly 2 elites and 1 rest!
        self.assertEqual(pmax[0]["elites"], 2)
        self.assertEqual(pmax[0]["rests"], 1)

    def test_unknown_char_generic_and_ux_guard(self) -> None:
        glacier_id = self.vocab.id("card", "GLACIER")
        alt_skip = self.vocab.id("card_reward_alt", "SKIP")
        raw = _pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.CARD_REWARD),
            in_combat=False,
            floor=4,
            seats=[(0, self.silent_cid, 12)],
            cards=[(int(S.Zone.OFFER), 0, 1, glacier_id, 1)],
            options=[(int(S.OptionKind.CARD_REWARD_ALT), 0, alt_skip)],
            actions=[(int(S.Verb.PICK_OFFER_CARD), 0, int(S.Table.CARDS)), (int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS))],
        )
        frame = parse_frame(raw)
        acts = self._make_actions([(0, 0.92, 3.0), (1, 0.08, 0.5)])
        meta = self.explainer.explain(frame, acts, frame_char="UNKNOWN", lang="zh")
        self.assertEqual(meta["source"], "generic")
        self.assertIsNone(meta["rule_agrees"])
        self.assertIn("当前牌组", meta["premise"])
        self.assertNotIn("牌厚", meta["premise"])
        self.assertIn("升级", acts[0]["reason"])
        self.assertIsNotNone(acts[0]["detail"])
        self.assertEqual(acts[0]["detail"]["verdict_tone"], "neutral")

        # UXGuard poison lethal overrides cleanly
        c_raw = _pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            seats=[(0, self.silent_cid, 10)],
        )
        c_frame = parse_frame(c_raw)
        c_acts = self._make_actions([(1, 1.0, 2.0), (0, 0.0, 1.0)])
        c_meta = self.explainer.explain(c_frame, c_acts, frame_char="SILENT", lang="zh", ux_guard_event="poison_lethal")
        self.assertEqual(c_meta["source"], "ux_guard")
        self.assertIn("中毒", c_acts[0]["reason"])
        self.assertEqual(c_acts[0]["reason_short"], "毒杀必死")


if __name__ == "__main__":
    unittest.main()
