"""Bit-exact parity & index_copy deduplication tests for CompiledSpireNet shared layout scatter."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import torch

_TESTS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _TESTS_DIR.parent
_REPO_DIR = _SERVER_DIR.parent
for _p in (str(_SERVER_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spire import schema as S
from spire.model import CompiledSpireNet, ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab
from test_server import _pack_obs_frame


def _count_index_copy(fn: Any) -> int:
    orig = torch.Tensor.index_copy
    cnt = [0]

    def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        cnt[0] += 1
        return orig(self, *args, **kwargs)

    torch.Tensor.index_copy = _wrapped  # type: ignore[method-assign]
    try:
        fn()
    finally:
        torch.Tensor.index_copy = orig  # type: ignore[method-assign]
    return cnt[0]


class CompiledLayoutScatterDedupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        cls.catalog = Catalog.load(_REPO_DIR / "vocab" / "catalog.json", cls.vocab)
        cls.tok = Tokenizer(
            cls.vocab,
            TokenizerConfig(
                pool_children=True,
                map_tokens="no_combat",
                coop_features=True,
                mend_target=True,
                cycle_ban=True,
                commit_select=True,
                forecast=True,
                calc=True,
                structured_obs=True,
                public_inputs_v2=True,
                calc5_inputs=True,
                calc6_inputs=True,
                calc6r6_inputs=True,
            ),
        )
        cid = lambda n: int(cls.vocab.categories["card"].index[n])
        rid = lambda n: int(cls.vocab.categories["relic"].index[n])
        pid = lambda n: int(cls.vocab.categories["power"].index[n])
        frames = [
            parse_frame(_pack_obs_frame(
                vocab_hash=cls.vocab.hash,
                catalog_hash=cls.catalog.hash,
                kind=int(S.Kind.COMBAT),
                in_combat=True,
                actions=[(int(S.Verb.PLAY_CARD), 0), (int(S.Verb.END_TURN), 0)],
                creatures=[(0, 1, 65, 5), (-1, 1, 42, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, cid("INFLAME"), 0),
                    (int(S.Zone.DRAW), 1, 1, cid("DEFEND_IRONCLAD"), 0),
                ],
                powers=[(0, pid("STRENGTH_POWER"), 2)],
                relics=[(int(S.ItemZone.OWNED), 0, rid("BURNING_BLOOD"), 0)],
                include_forecast=True,
                include_calc=True,
                include_struct_ref=True,
                include_public_v2=True,
                include_calc5=True,
                include_calc6=True,
            )),
            parse_frame(_pack_obs_frame(
                vocab_hash=cls.vocab.hash,
                catalog_hash=cls.catalog.hash,
                kind=int(S.Kind.SHOP),
                in_combat=False,
                actions=[(int(S.Verb.CHOOSE_OPTION), 0), (int(S.Verb.PROCEED), 0)],
                options=[(int(S.OptionKind.SHOP_ENTRY), 0, 0, 150, int(S.Table.RELICS), 0)],
                relics=[(int(S.ItemZone.OFFER), -1, rid("MEMBERSHIP_CARD"), 0)],
                include_forecast=True,
                include_calc=True,
                include_struct_ref=True,
                include_public_v2=True,
                include_calc5=True,
                include_calc6=True,
            )),
        ]
        cls.batch = cls.tok.collate([cls.tok.encode(f) for f in frames])

    def test_shared_layout_scatter_bit_exact_and_single_scatter(self) -> None:
        import torch._dynamo as dynamo

        combos = {
            "ironclad_v1v2_calc56": dict(
                calc5_inputs=True, calc6_inputs=True, calc6r6_inputs_v1=True,
                ironclad_control_v1=True, ironclad_control_v2=True,
            ),
            "silent_v1v2_calc56": dict(
                calc5_inputs=True, calc6_inputs=True, calc6r6_inputs_v1=True,
                silent_control_v1=True, silent_control_v2=True,
            ),
            "necro_v1v2_calc56": dict(
                calc5_inputs=True, calc6_inputs=True, calc6r6_inputs_v1=True,
                necro_control_v1=True, necro_control_v2=True,
            ),
            "orb_calc56": dict(
                calc5_inputs=True, calc6_inputs=True, calc6r6_inputs_v1=True,
                orb_control_v1=True,
            ),
            "orb_only": dict(orb_control_v1=True),
        }
        prev_disable = dynamo.config.disable
        dynamo.config.disable = True
        try:
            for name, flags in combos.items():
                torch.manual_seed(42)
                mcfg = ModelConfig(
                    d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32,
                    structured_obs=True, public_inputs_v2=True,
                    **flags,
                )
                net = SpireNet(self.tok.layout, mcfg, self.catalog).eval()
                with torch.no_grad():
                    for p in net.parameters():
                        if p.abs().max() == 0:
                            p.normal_(0.0, 0.03)
                cnet = CompiledSpireNet(net, backend="eager")
                with torch.no_grad():
                    o_eager = net(self.batch)
                    o_comp = cnet(self.batch)
                for k in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred"):
                    self.assertTrue(
                        torch.equal(o_eager[k], o_comp[k]),
                        msg=f"Bit-exact mismatch on {name}/{k}",
                    )
                # Exactly 4 index_copy calls total: 1x H + shared (full_types, full_raw, R_all)
                with torch.no_grad():
                    n_ic = _count_index_copy(lambda: cnet(self.batch))
                self.assertEqual(n_ic, 4, msg=f"{name}: expected 4 index_copy calls, got {n_ic}")
        finally:
            dynamo.config.disable = prev_disable


if __name__ == "__main__":
    unittest.main()
