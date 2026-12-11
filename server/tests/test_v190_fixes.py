"""Regression test suite for SpireAdvisor v1.9.0 fixes & STS2 v0.115.0 adaptation."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_DIR = _SERVER_DIR.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from spire import schema as S
from spire.proto import parse_frame
from spire.vocab import Catalog, Vocab
from ux_guard import UXGuard, UXGuardConfig

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from test_server import _pack_obs_frame


def _mutable_frame(raw_bytes: bytes) -> SimpleNamespace:
    fr = parse_frame(raw_bytes)
    return SimpleNamespace(
        gvals=np.array(fr.gvals, dtype=np.int32),
        tables=[np.array(t, copy=True) if t is not None else None for t in fr.tables],
        episode_id=fr.episode_id,
        step_id=fr.step_id,
        n_actions=fr.n_actions,
    )


class V190VocabAndStaticTests(unittest.TestCase):
    def test_fair_localization_v01150(self) -> None:
        loc_path = _REPO_DIR / "vocab" / "fair-localization-eng.json"
        self.assertTrue(loc_path.is_file())
        data = json.loads(loc_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("commit"), "5b7e59a8")
        self.assertEqual(data.get("language"), "eng")
        tables = data["tables"]
        self.assertIn("cards", tables)
        self.assertIn("events", tables)
        desc = tables["cards"]["HARMONIC_SHIELD.description"]
        self.assertIn("{Block:diff()}", desc)
        self.assertNotIn("{CalculatedBlock:diff()}", desc)

    def test_removal_ratings_the_gambit_bumped(self) -> None:
        vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        raw = json.loads((_REPO_DIR / "vocab" / "removal-ratings.json").read_text(encoding="utf-8"))
        self.assertEqual(int(raw["vocab_hash"]), vocab.hash)
        self.assertGreaterEqual(int(raw["ratings"]["THE_GAMBIT"]), 3)

    def test_no_int64_scatter_reduce_in_calc6r6_modules(self) -> None:
        for rel in (
            "server/spire/dominated_and_power_first_v1.py",
            "server/spire/enchant_select_v1.py",
        ):
            src = (_REPO_DIR / rel).read_text(encoding="utf-8")
            self.assertNotIn("dtype=torch.long).scatter_reduce", src, msg=rel)
            for m in re.finditer(r"scatter_reduce\s*\(", src):
                window = src[max(0, m.start() - 260) : m.start() + 120]
                self.assertNotIn(
                    "dtype=torch.long",
                    window,
                    msg=f"int64 scatter_reduce found near offset {m.start()} in {rel}",
                )

    def test_no_int64_atomic_ops_in_spire_modules(self) -> None:
        """Guard all server/spire/*.py modules against int64 index_add / scatter_reduce (Apple M1 MPS Metal lacks 64-bit integer atomics)."""
        atomic_ops = {"index_add", "index_add_", "scatter_reduce", "scatter_reduce_", "scatter_add", "scatter_add_"}
        violations: list[str] = []
        for py_path in sorted((_SERVER_DIR / "spire").glob("*.py")):
            src = py_path.read_text(encoding="utf-8")
            lines = src.splitlines()
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in atomic_ops:
                    recv = node.func.value
                    s = getattr(recv, "lineno", node.lineno) - 1
                    e = getattr(recv, "end_lineno", s + 1)
                    recv_src = "\n".join(lines[s:e])
                    if ("torch.long" in recv_src or "torch.int64" in recv_src) and "torch.int32" not in recv_src:
                        violations.append(f"{py_path.name}:{node.lineno} ({node.func.attr}): {recv_src.strip()}")
        self.assertEqual(violations, [], msg="int64 atomic op(s) found:\n" + "\n".join(violations))

    def test_calc6r6_modules_int32_index_add_runtime(self) -> None:
        """Exercise all int32 index_add paths in DominatedAndPowerFirstV1Module & EnchantSelectV1Module."""
        import torch
        from spire.dominated_and_power_first_v1 import DominatedAndPowerFirstV1Module
        from spire.enchant_select_v1 import EnchantSelectV1Module
        from spire.tokenize import Ent, Tokenizer, TokenizerConfig

        vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        catalog = Catalog.load(_REPO_DIR / "vocab" / "catalog.json", vocab)
        cid = lambda name: int(vocab.categories["card"].index[name])
        rid = lambda name: int(vocab.categories["relic"].index[name])
        pid = lambda name: int(vocab.categories["power"].index[name])

        tcfg = TokenizerConfig(
            pool_children=True,
            map_tokens="no_combat",
            coop_features=True,
            mend_target=True,
            cycle_ban=True,
            commit_select=True,
            forecast=False,
            calc=False,
        )
        tok = Tokenizer(vocab, tcfg)
        frames = [
            parse_frame(_pack_obs_frame(
                vocab_hash=vocab.hash, catalog_hash=catalog.hash,
                kind=int(S.Kind.COMBAT), in_combat=True,
                actions=[(int(S.Verb.PLAY_CARD), 0), (int(S.Verb.END_TURN), 0)],
                creatures=[(0, 1, 60, 0), (-1, 1, 30, 0)],
                cards=[(int(S.Zone.HAND), 0, 1, cid("INFLAME"), 0)],
                powers=[(0, pid("STRENGTH_POWER"), 2)],
                relics=[(int(S.ItemZone.OWNED), 0, rid("BURNING_BLOOD"), 0)],
            )),
            parse_frame(_pack_obs_frame(
                vocab_hash=vocab.hash, catalog_hash=catalog.hash,
                kind=int(S.Kind.SHOP), in_combat=False,
                actions=[(int(S.Verb.CHOOSE_OPTION), 0), (int(S.Verb.PROCEED), 0)],
                options=[(int(S.OptionKind.SHOP_ENTRY), 0, 0, 150, int(S.Table.RELICS), 0)],
                relics=[(int(S.ItemZone.OFFER), -1, rid("MEMBERSHIP_CARD"), 0)],
            )),
            parse_frame(_pack_obs_frame(
                vocab_hash=vocab.hash, catalog_hash=catalog.hash,
                kind=int(S.Kind.CARD_SELECT), kind_sub=int(S.CardSelectSub.DECK_ENCHANT), in_combat=False,
                actions=[(int(S.Verb.SELECT_CARD), 0)],
                cards=[
                    (int(S.Zone.CHOICE), 0, 1, cid("STRIKE_IRONCLAD"), 0),
                    (int(S.Zone.PREVIEW), 1, 1, cid("DEFEND_IRONCLAD"), 0),
                ],
                relics=[(int(S.ItemZone.OWNED), 0, rid("BURNING_BLOOD"), 0)],
            )),
        ]
        batch = tok.collate([tok.encode(f) for f in frames])
        B, T = batch["tok_mask"].shape
        dp1 = DominatedAndPowerFirstV1Module(tok.layout, 32, catalog, 0.02).eval()
        es1 = EnchantSelectV1Module(tok.layout, 32, catalog, 0.02).eval()
        is_prev = (batch["types"] == int(Ent.CARD)) & (batch["raw"][:, es1._c_zone] == int(S.Zone.PREVIEW))
        batch["raw"][is_prev, es1._c_ench] = 2
        batch["raw"][is_prev, es1._c_eamt] = 1
        with torch.no_grad():
            dp_full = dp1.extract_features_compact(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T, torch.float32)
            dp_comb = dp1.extract_features_combat_only(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T, torch.float32)
            es_fast = es1.extract_features_fast(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T, torch.float32)
        self.assertEqual(len(dp_full), 9)
        self.assertEqual(len(dp_comb), 3)
        self.assertEqual(len(es_fast), 8)
        for t in (*dp_full, *dp_comb, *es_fast):
            if t.is_floating_point():
                self.assertTrue(torch.isfinite(t).all())


class V190UXGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        cls.catalog = Catalog.load(_REPO_DIR / "vocab" / "catalog.json", cls.vocab)
        cls.guard = UXGuard(cls.vocab, S, UXGuardConfig(), catalog=cls.catalog)

    def _card_id(self, name: str) -> int:
        return int(self.vocab.categories["card"].index[name])

    def _relic_id(self, name: str) -> int:
        return int(self.vocab.categories["relic"].index[name])

    def _power_id(self, name: str) -> int:
        return int(self.vocab.categories["power"].index[name])

    def _prompt_id(self, key: str) -> int:
        return int(self.vocab.categories["prompt_key"].index[key])

    def _reward_type_id(self, name: str) -> int:
        return int(self.vocab.categories["enum:RewardType"].index[name])

    def test_catalog_loads_all_curses(self) -> None:
        self.assertGreaterEqual(len(self.guard.curse_card_ids), 10)
        self.assertIn(self._card_id("CLUMSY"), self.guard.curse_card_ids)
        self.assertIn(self._card_id("REGRET"), self.guard.curse_card_ids)
        self.assertIn(self._card_id("ASCENDERS_BANE"), self.guard.curse_card_ids)
        self.assertNotIn(self._card_id("STRIKE_IRONCLAD"), self.guard.curse_card_ids)

    def test_the_gambit_and_galactic_dust_block_poison_lethal(self) -> None:
        base_frame = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            actions=[(int(S.Verb.PLAY_CARD), 0), (int(S.Verb.END_TURN), 0)],
            creatures=[(0, 1, 60, 0), (-1, 1, 10, 12)],
        ))
        base_frame.tables[int(S.Table.CREATURES)][1, int(S.CreatureCol.POISON_NEXT_TURN)] = 12
        logits = np.array([5.0, 1.0], dtype=np.float32)
        res_base = self.guard.evaluate("g_base", base_frame, logits, peek=True)
        self.assertEqual(res_base.event, "poison_lethal")
        self.assertEqual(res_base.chosen, 1)

        gambit_frame = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            actions=[(int(S.Verb.PLAY_CARD), 0), (int(S.Verb.END_TURN), 0)],
            creatures=[(0, 1, 60, 0), (-1, 1, 10, 12)],
            powers=[(0, self._power_id("THE_GAMBIT_POWER"), 1)],
        ))
        gambit_frame.tables[int(S.Table.CREATURES)][1, int(S.CreatureCol.POISON_NEXT_TURN)] = 12
        res_gambit = self.guard.evaluate("g_gambit", gambit_frame, logits, peek=True)
        self.assertIsNone(res_gambit.event)
        self.assertEqual(res_gambit.chosen, 0)

        dust_frame = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            actions=[(int(S.Verb.PLAY_CARD), 0), (int(S.Verb.END_TURN), 0)],
            creatures=[(0, 1, 60, 0), (-1, 1, 10, 12)],
            relics=[(int(S.ItemZone.OWNED), 0, self._relic_id("GALACTIC_DUST"), 0)],
        ))
        dust_frame.tables[int(S.Table.CREATURES)][1, int(S.CreatureCol.POISON_NEXT_TURN)] = 12
        res_dust = self.guard.evaluate("g_dust", dust_frame, logits, peek=True)
        self.assertIsNone(res_dust.event)
        self.assertEqual(res_dust.chosen, 0)

    def test_lava_lamp_wing_charm_and_ectoplasm_reward_order(self) -> None:
        rt_relic = self._reward_type_id("Relic")
        rt_card = self._reward_type_id("Card")
        rt_gold = self._reward_type_id("Gold")

        for relic_name in ("LAVA_LAMP", "WING_CHARM"):
            frame = _mutable_frame(_pack_obs_frame(
                vocab_hash=self.vocab.hash,
                catalog_hash=self.catalog.hash,
                kind=int(S.Kind.REWARD),
                in_combat=False,
                actions=[
                    (int(S.Verb.CHOOSE_OPTION), 0),
                    (int(S.Verb.CHOOSE_OPTION), 1),
                    (int(S.Verb.PROCEED), 0),
                ],
                options=[
                    (int(S.OptionKind.REWARD_ITEM), 0, rt_card, 0, -1, -1),
                    (int(S.OptionKind.REWARD_ITEM), 1, rt_relic, 0, int(S.Table.RELICS), 0),
                ],
                relics=[(int(S.ItemZone.OFFER), -1, self._relic_id(relic_name), 0)],
            ))
            res = self.guard.evaluate("g_rew_" + relic_name, frame, np.array([5.0, 2.0, 0.0], dtype=np.float32), peek=True)
            self.assertEqual(res.event, "reward_relic_order", msg=relic_name)
            self.assertEqual(res.reason, relic_name)
            self.assertEqual(res.chosen, 1)

        fb_bowler = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.REWARD),
            in_combat=False,
            actions=[
                (int(S.Verb.CHOOSE_OPTION), 0),
                (int(S.Verb.CHOOSE_OPTION), 1),
                (int(S.Verb.PROCEED), 0),
            ],
            options=[
                (int(S.OptionKind.REWARD_ITEM), 0, rt_gold, 0, -1, -1),
                (int(S.OptionKind.REWARD_ITEM), 1, rt_relic, 0, int(S.Table.RELICS), 0),
            ],
            relics=[(int(S.ItemZone.OFFER), -1, self._relic_id("BOWLER_HAT"), 0)],
        ))
        res_bowler = self.guard.evaluate("g_bowler", fb_bowler, np.array([5.0, 2.0, 0.0], dtype=np.float32), peek=True)
        self.assertEqual(res_bowler.event, "reward_relic_order")
        self.assertEqual(res_bowler.reason, "BOWLER_HAT")
        self.assertEqual(res_bowler.chosen, 1)

        fb_ecto = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.REWARD),
            in_combat=False,
            actions=[
                (int(S.Verb.CHOOSE_OPTION), 0),
                (int(S.Verb.CHOOSE_OPTION), 1),
                (int(S.Verb.PROCEED), 0),
            ],
            options=[
                (int(S.OptionKind.REWARD_ITEM), 0, rt_gold, 0, -1, -1),
                (int(S.OptionKind.REWARD_ITEM), 1, rt_relic, 0, int(S.Table.RELICS), 1),
            ],
            relics=[
                (int(S.ItemZone.OWNED), 0, self._relic_id("ECTOPLASM"), 0),
                (int(S.ItemZone.OFFER), -1, self._relic_id("BOWLER_HAT"), 0),
            ],
        ))
        res_ecto = self.guard.evaluate("g_ecto", fb_ecto, np.array([5.0, 2.0, 0.0], dtype=np.float32), peek=True)
        self.assertIsNone(res_ecto.event)
        self.assertEqual(res_ecto.chosen, 0)

    def test_dollys_mirror_bans_curse_copy_when_non_curse_exists(self) -> None:
        pk_mirror = self._prompt_id("relics/DOLLYS_MIRROR.selectionScreenPrompt")
        frame = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.CARD_SELECT),
            in_combat=False,
            actions=[
                (int(S.Verb.SELECT_CARD), 0),
                (int(S.Verb.SELECT_CARD), 1),
            ],
            cards=[
                (int(S.Zone.DECK), 0, 1, self._card_id("CLUMSY"), 0),
                (int(S.Zone.DECK), 1, 1, self._card_id("STRIKE_IRONCLAD"), 0),
            ],
        ))
        frame.gvals[int(S.G.PROMPT_KEY)] = pk_mirror
        res = self.guard.evaluate("g_mirror", frame, np.array([6.0, 1.0], dtype=np.float32), peek=True)
        self.assertEqual(res.event, "dollys_mirror_curse")
        self.assertEqual(res.chosen, 1)
        self.assertIn(0, res.extra_banned)

        frame_all = _mutable_frame(_pack_obs_frame(
            vocab_hash=self.vocab.hash,
            catalog_hash=self.catalog.hash,
            kind=int(S.Kind.CARD_SELECT),
            in_combat=False,
            actions=[(int(S.Verb.SELECT_CARD), 0), (int(S.Verb.SELECT_CARD), 1)],
            cards=[
                (int(S.Zone.DECK), 0, 1, self._card_id("CLUMSY"), 0),
                (int(S.Zone.DECK), 1, 1, self._card_id("REGRET"), 0),
            ],
        ))
        frame_all.gvals[int(S.G.PROMPT_KEY)] = pk_mirror
        res_all = self.guard.evaluate("g_mirror_all", frame_all, np.array([6.0, 1.0], dtype=np.float32), peek=True)
        self.assertIsNone(res_all.event)
        self.assertEqual(res_all.chosen, 0)

    def test_fiddle_gambling_chip_safeguard_and_exemptions(self) -> None:
        pk_chip = self._prompt_id("relics/GAMBLING_CHIP.selectionScreenPrompt")
        fiddle_id = self._relic_id("FIDDLE")
        tingsha_id = self._relic_id("TINGSHA")
        bandages_id = self._relic_id("TOUGH_BANDAGES")

        def _make_frame(relic_ids: list[int], card_names: list[str], sly_bit: bool = False):
            fr = _mutable_frame(_pack_obs_frame(
                vocab_hash=self.vocab.hash,
                catalog_hash=self.catalog.hash,
                kind=int(S.Kind.CARD_SELECT),
                in_combat=True,
                actions=[
                    (int(S.Verb.SELECT_CARD), 0),
                    (int(S.Verb.CONFIRM_SELECTION), 0),
                ],
                cards=[(int(S.Zone.HAND), i, 1, self._card_id(cn), 0) for i, cn in enumerate(card_names)],
                relics=[(int(S.ItemZone.OWNED), 0, rid, 0) for rid in relic_ids],
            ))
            fr.gvals[int(S.G.PROMPT_KEY)] = pk_chip
            if sly_bit:
                fr.tables[int(S.Table.CARDS)][0, int(S.CardCol.KEYWORD_BITS)] = 1 << 5
            return fr

        logits = np.array([6.0, 1.0], dtype=np.float32)

        r1 = self.guard.evaluate("g_f1", _make_frame([fiddle_id], ["STRIKE_SILENT"]), logits, peek=True)
        self.assertEqual(r1.event, "fiddle_gambling_chip")
        self.assertEqual(r1.chosen, 1)

        r2 = self.guard.evaluate("g_f2", _make_frame([fiddle_id, tingsha_id], ["STRIKE_SILENT"]), logits, peek=True)
        self.assertIsNone(r2.event)
        self.assertEqual(r2.chosen, 0)

        r3 = self.guard.evaluate("g_f3", _make_frame([fiddle_id, bandages_id], ["STRIKE_SILENT"]), logits, peek=True)
        self.assertIsNone(r3.event)
        self.assertEqual(r3.chosen, 0)

        r4 = self.guard.evaluate("g_f4", _make_frame([fiddle_id], ["REFLEX"]), logits, peek=True)
        self.assertIsNone(r4.event)
        self.assertEqual(r4.chosen, 0)

        r5 = self.guard.evaluate("g_f5", _make_frame([fiddle_id], ["STRIKE_SILENT"], sly_bit=True), logits, peek=True)
        self.assertIsNone(r5.event)
        self.assertEqual(r5.chosen, 0)


class V190StartServerLauncherTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell test")
    def test_start_server_ps1_store_stub_and_dll_error_classifier(self) -> None:
        ps_path = str(_REPO_DIR / "server" / "start_server.ps1")
        script = f"""
$raw = Get-Content -LiteralPath '{ps_path}' -Raw -Encoding UTF8
$ast = [System.Management.Automation.Language.Parser]::ParseInput($raw, [ref]$null, [ref]$null)
$funcs = $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }}, $true)
foreach ($fn in $funcs) {{
    if ($fn.Name -in @('Test-IsWindowsStoreStub', 'Test-PythonDepsDetail')) {{
        Invoke-Expression $fn.Extent.Text
    }}
}}
# 1) A real non-reparse executable inside a fake WindowsApps path must NOT be misclassified as a stub
$tmp = Join-Path $env:TEMP ('sp_fake_windowsapps_' + $PID)
$wa = Join-Path $tmp 'Microsoft\\WindowsApps'
New-Item -ItemType Directory -Force -Path $wa | Out-Null
$fakePy = Join-Path $wa 'python3.11.exe'
Set-Content -LiteralPath $fakePy -Value ('X' * 4096) -Encoding Ascii
$isStubReal = Test-IsWindowsStoreStub $fakePy

# 2) Mock Invoke-NativeCapture to verify Test-PythonDepsDetail circuit-breaker classifications
$script:MockOut = ''
function Invoke-NativeCapture {{ param([string]$Exe, [string[]]$Arguments) return @{{ ExitCode = 1; Output = $script:MockOut }} }}

$script:MockOut = 'OSError: [WinError 126] The specified module could not be found. Error loading c10.dll'
$r126 = Test-PythonDepsDetail -PyExe $fakePy

$script:MockOut = 'OSError: [WinError 1455] The paging file is too small for this operation to complete.'
$r1455 = Test-PythonDepsDetail -PyExe $fakePy

$script:MockOut = "ModuleNotFoundError: No module named 'torch'"
$rNoMod = Test-PythonDepsDetail -PyExe $fakePy

Remove-Item -LiteralPath $tmp -Recurse -Force
Write-Output ("stubReal=$isStubReal;e126=$($r126.IsSystemEnvError);e1455=$($r1455.IsSystemEnvError);eNoMod=$($rNoMod.IsSystemEnvError)")
"""
        cp = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(cp.returncode, 0, msg=cp.stderr)
        out = cp.stdout.strip().splitlines()[-1]
        self.assertEqual(out, "stubReal=False;e126=True;e1455=True;eNoMod=False")


if __name__ == "__main__":
    unittest.main()
