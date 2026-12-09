"""Real-time zero-prose model telemetry for SpireAdvisor (`op: "explain"`).

Reads what SpireNet actually responded to across the full network (all domain feature modules,
all Transformer Self-Attention layers, action head, and Critic heads) in a single batched
``torch.inference_mode()`` forward pass — with zero human-authored coaching prose, zero mutation
of :class:`~spire.history.PublicHistory` or :class:`~spire.cycle.CycleBan`, and zero impact on
``op: "infer"`` latency.
"""
from __future__ import annotations

import math
import struct
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from spire.model import BatchFastFlags
from spire.proto import Frame, fnv1a32, parse_frame
from spire.schema import (
    DIR_OFFSET,
    DIR_STRIDE,
    GLOBAL_LEN,
    GLOBAL_OFFSET,
    N_TABLES,
    WORD,
    ActionCol,
    CardCol,
    CardSelectSub,
    CreatureCol,
    CreatureKind,
    FoeCol,
    G,
    IntentCol,
    ItemZone,
    Kind,
    OptionCol,
    OptionFlag,
    OptionKind,
    OrbCol,
    PotionCol,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    Table,
    TurnCol,
    TurnFlag,
    VarCol,
    Verb,
    Zone,
)
from spire.tokenize import Ent, batch_to
from spire.vocab import Catalog, Vocab

_I32_LE = struct.Struct("<i")
_GLOBAL_S = struct.Struct(f"<{GLOBAL_LEN}i")

# Multi-candidate runner-up threshold (>= 1/5 = 20% probability share)
MAX_COMPETITIVE_CANDIDATES = 3
CLOSE_CANDIDATE_MIN_PROB = 0.20

# Full-network median-centered counterfactual log-odds thresholds (in nats)
MIN_BOOST_IMPACT = 0.15         # Minimum pairwise log-odds shift Δ(z_r - z_ref) for boosts_pick (+)
MIN_HIGH_ATTN_IMPACT = 0.10     # Minimum pairwise log-odds shift when peak Self-Attention head >= 30%
HIGH_ATTN_PEAK_MIN = 0.30
MIN_BOOST_SELF_RISE = 0.08      # Minimum median-centered rise (+Δz_r) on candidate r itself
MIN_BOOST_SELF_SHARE = 0.35     # Candidate r must account for >= 35% of pairwise Δ(z_r - z_ref)
MIN_HURT_SELF_DROP = 0.22       # Minimum median-centered drop (-Δz_r) on runner-up candidate (-)
MIN_HURT_IMPACT = 0.25          # Minimum pairwise disadvantage vs #1 for hurts_pick (-)
MIN_RIVAL_PENALTY = 0.30        # Minimum median-centered drop (-Δz_ref) on #2 for penalizes_alt
MIN_PENALTY_IMPACT = 0.30       # Minimum pairwise margin gain Δ(z_r - z_ref) for penalizes_alt
ENTITY_COMPARABLE_RATIO = 0.36  # Keep up to max_factors comparable entity drivers
MAX_ENTITY_PROBES_GPU = 64      # Covers full Act-3 kits (grouped non-starter cards + active relics + potions) in 1 GPU batch
MAX_ENTITY_PROBES_CPU = 32      # Balanced single-batch cap on CPU-only fallback
DEFAULT_MAX_FACTORS = 3

_BASIC_CARD_PREFIXES = ("STRIKE_", "DEFEND_")
_BASIC_CARD_EXACT = frozenset({"STRIKE", "DEFEND"})
_STARTER_BASIC_CARDS = frozenset(
    {
        "ASCENDERS_BANE",
        "BASH",
        "BODYGUARD",
        "DUALCAST",
        "FALLING_STAR",
        "FOOLISH_SHOT",
        "NEUTRALIZE",
        "SURVIVOR",
        "UNLEASH",
        "VENERATE",
        "ZAP",
    }
)
_CURSE_OR_STATUS_CARDS = frozenset(
    {
        "ASCENDERS_BANE",
        "BURN",
        "CLUMSY",
        "DAZED",
        "DECAY",
        "DISINTEGRATION",
        "DOUBT",
        "GUILTY",
        "INJURY",
        "MIND_ROT",
        "NORMALITY",
        "PAIN",
        "PARASITE",
        "REGRET",
        "SHAME",
        "SLIMED",
        "SLOTH",
        "VOID",
        "WASTE_AWAY",
        "WOUND",
        "WRITHE",
    }
)

# Default Floor-1 character starter relics (present at start of every run; upgraded boss-swap starters are NOT here)
_DEFAULT_STARTER_RELICS = frozenset(
    {
        "BOUND_PHYLACTERY",
        "BURNING_BLOOD",
        "CRACKED_CORE",
        "DIVINE_RIGHT",
        "RING_OF_THE_SNAKE",
        "SONG_BOW",
    }
)

# Pure one-time "Upon pickup" relics whose effect permanently resolved at pickup (Status remains Normal).
_SPENT_UPON_PICKUP_RELICS = frozenset(
    {
        "ALCHEMICAL_COFFER",
        "ARCANE_SCROLL",
        "ARCHAIC_TOOTH",
        "ASTROLABE",
        "BEAUTIFUL_BRACELET",
        "CALLING_BELL",
        "CAULDRON",
        "CIRCLET",
        "CLAWS",
        "CURSED_PEARL",
        "DISTINGUISHED_CAPE",
        "DOLLYS_MIRROR",
        "DOWSING_ROD",
        "DUSTY_TOME",
        "ELECTRIC_SHRYMP",
        "EMPTY_CAGE",
        "FAKE_LEES_WAFFLE",
        "FAKE_MANGO",
        "FAKE_MERCHANTS_RUG",
        "FRAGRANT_MUSHROOM",
        "GLASS_EYE",
        "GNARLED_HAMMER",
        "GOLDEN_COMPASS",
        "GOLDEN_PEARL",
        "HEFTY_TABLET",
        "JEWELRY_BOX",
        "KALEIDOSCOPE",
        "KIFUDA",
        "LARGE_CAPSULE",
        "LEAD_PAPERWEIGHT",
        "LEAFY_POULTICE",
        "LEES_WAFFLE",
        "LOOMING_FRUIT",
        "LOST_COFFER",
        "MANGO",
        "MASSIVE_SCROLL",
        "NEOWS_BONES",
        "NEOWS_SACRIFICE",
        "NEOWS_TALISMAN",
        "NEOWS_TORMENT",
        "NEW_LEAF",
        "NUTRITIOUS_OYSTER",
        "NUTRITIOUS_SOUP",
        "OLD_COIN",
        "ORRERY",
        "PAELS_CLAW",
        "PAELS_GROWTH",
        "PAELS_HORN",
        "PANDORAS_BOX",
        "PEAR",
        "PHIAL_HOLSTER",
        "POMANDER",
        "POTION_BELT",
        "PRECARIOUS_SHEARS",
        "PRECISE_SCISSORS",
        "PRESERVED_FOG",
        "PUNCH_DAGGER",
        "ROYAL_STAMP",
        "SAND_CASTLE",
        "SCROLL_BOXES",
        "SEA_GLASS",
        "SERE_TALON",
        "SIGNET_RING",
        "SMALL_CAPSULE",
        "STORYBOOK",
        "STRAWBERRY",
        "TANXS_WHISTLE",
        "TINY_HOUSE",
        "TOUCH_OF_OROBAS",
        "TRI_BOOMERANG",
        "VINE_BRACELET",
        "WAR_PAINT",
        "WHETSTONE",
        "WONGO_CUSTOMER_APPRECIATION_BADGE",
        "YUMMY_COOKIE",
    }
)


def _finite(x: float, fallback: float = 0.0) -> float:
    return x if math.isfinite(x) else fallback


def _signed_i32(u32: int) -> int:
    u = int(u32) & 0xFFFFFFFF
    return u - (1 << 32) if u >= (1 << 31) else u


def _vocab_key(vocab: Vocab, cat: str, vid: int) -> str:
    if cat not in vocab:
        return f"#{vid}"
    entries = vocab[cat].entries
    if 0 <= vid < len(entries):
        name = entries[vid]
        if not name.startswith("<"):
            return name
    return f"#{vid}"


def _is_vanilla_strike_defend(key: str) -> bool:
    up = key.upper()
    return up in _BASIC_CARD_EXACT or any(up.startswith(p) for p in _BASIC_CARD_PREFIXES)


def _is_basic_starter_key(key: str) -> bool:
    up = key.upper()
    return _is_vanilla_strike_defend(up) or up in _STARTER_BASIC_CARDS


def _is_curse_or_status_card(key: str, catalog: Catalog | None, cid_v: int) -> bool:
    up = key.upper()
    if up in _CURSE_OR_STATUS_CARDS:
        return True
    if catalog is not None and cid_v > 0:
        rec = catalog.entry("card", cid_v, 0)
        if isinstance(rec, Mapping):
            ctype = str(rec.get("type") or "")
            if ctype in ("Curse", "Status"):
                return True
    return False


def _is_spent_pickup_relic(key: str, catalog: Catalog | None, relic_vid: int) -> bool:
    up = key.upper()
    if up in _SPENT_UPON_PICKUP_RELICS:
        return True
    if catalog is not None and relic_vid > 0:
        rec = catalog.entry("relic", relic_vid, 0)
        if isinstance(rec, Mapping):
            txt = str(rec.get("text") or "").strip().lower()
            if txt.startswith("upon pickup"):
                ongoing = ("whenever ", "at the start", "at the end", "every ", "combat", "each turn", "on turn ")
                if not any(tok in txt for tok in ongoing):
                    return True
    return False


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def patch_frame_inplace(
    frame: Frame,
    *,
    gvals_patch: Mapping[int, int] | None = None,
    v1_edits: Mapping[int, np.ndarray] | None = None,
    turn_edit: np.ndarray | None = None,
    foe_edit: np.ndarray | None = None,
) -> Frame:
    """Build a schema-valid binary :class:`Frame` with in-place value edits (row counts unchanged)."""
    buf = bytearray(frame.payload)

    if gvals_patch:
        g_list = list(frame.gvals)
        for idx, val in gvals_patch.items():
            g_list[int(idx)] = int(val)
        _GLOBAL_S.pack_into(buf, GLOBAL_OFFSET, *g_list)

    if v1_edits:
        f_dir = frame.directory
        for tid_raw, arr in v1_edits.items():
            tid = int(tid_raw)
            assert 0 <= tid < N_TABLES
            orig = frame.tables[tid]
            assert orig is not None and arr.shape == orig.shape, (
                f"table {tid} shape changed from {None if orig is None else orig.shape} to {arr.shape}"
            )
            raw_b = np.ascontiguousarray(arr, dtype="<i4").tobytes()
            off = int(f_dir[tid, 3])
            buf[off : off + len(raw_b)] = raw_b
            h_i32 = _signed_i32(fnv1a32(raw_b))
            dir_hash_off = DIR_OFFSET + (tid * DIR_STRIDE + 4) * WORD
            _I32_LE.pack_into(buf, dir_hash_off, h_i32)

    if turn_edit is not None and frame.cc_off is not None and frame.turn is not None:
        assert turn_edit.shape == frame.turn.shape
        raw_b = np.ascontiguousarray(turn_edit, dtype="<i4").tobytes()
        off = int(frame.cc_off[0]) * WORD
        buf[off : off + len(raw_b)] = raw_b
        _I32_LE.pack_into(buf, off - WORD, _signed_i32(fnv1a32(raw_b)))

    if foe_edit is not None and frame.cc_off is not None and frame.foe is not None:
        assert foe_edit.shape == frame.foe.shape
        raw_b = np.ascontiguousarray(foe_edit, dtype="<i4").tobytes()
        off = int(frame.cc_off[1]) * WORD
        buf[off : off + len(raw_b)] = raw_b
        _I32_LE.pack_into(buf, off - WORD, _signed_i32(fnv1a32(raw_b)))

    return parse_frame(bytes(buf))


def _action_semantic_sig(frame: Frame, action_row: int) -> tuple[int, ...]:
    acts = frame.tables[Table.ACTIONS]
    cards = frame.tables[Table.CARDS]
    if acts is None or not (0 <= action_row < len(acts)):
        return (action_row,)
    verb = int(acts[action_row, ActionCol.VERB])
    st = int(acts[action_row, ActionCol.SRC_TABLE])
    sr = int(acts[action_row, ActionCol.SRC_ROW])
    tgt = int(acts[action_row, ActionCol.TGT_ROW])
    aux = int(acts[action_row, ActionCol.AUX])
    if st == int(Table.CARDS) and cards is not None and 0 <= sr < len(cards):
        return (
            verb,
            st,
            tgt,
            aux,
            int(cards[sr, CardCol.CARD_ID]),
            int(cards[sr, CardCol.UPGRADE_LEVEL]),
            int(cards[sr, CardCol.ENERGY_COST]),
            int(cards[sr, CardCol.ENCHANT_ID]),
        )
    return (verb, st, sr, tgt, aux)


def _inspect_choice_card(frame: Frame, vocab: Vocab, action_row: int) -> tuple[int, bool]:
    acts = frame.tables[Table.ACTIONS]
    cards = frame.tables[Table.CARDS]
    options = frame.tables[Table.OPTIONS]
    if acts is None or not (0 <= action_row < len(acts)):
        return (0, False)
    verb = int(acts[action_row, ActionCol.VERB])
    st = int(acts[action_row, ActionCol.SRC_TABLE])
    sr = int(acts[action_row, ActionCol.SRC_ROW])
    if verb in (int(Verb.SKIP), int(Verb.PROCEED), int(Verb.CANCEL)):
        return (0, True)
    if st == int(Table.CARDS) and cards is not None and 0 <= sr < len(cards):
        return (int(cards[sr, CardCol.CARD_ID]), False)
    if st == int(Table.OPTIONS) and options is not None and 0 <= sr < len(options):
        okind = int(options[sr, OptionCol.KIND])
        if okind == int(OptionKind.CARD_REWARD_ALT):
            okey = _vocab_key(vocab, "card_reward_alt", int(options[sr, OptionCol.KEY_ID])).upper()
            if okey == "SKIP":
                return (0, True)
        ref_t = int(options[sr, OptionCol.REF_TABLE])
        ref_r = int(options[sr, OptionCol.REF_ROW])
        if ref_t == int(Table.CARDS) and cards is not None and 0 <= ref_r < len(cards):
            return (int(cards[ref_r, CardCol.CARD_ID]), False)
    return (0, False)


def _action_owned_sources(frame: Frame, action_row: int) -> set[tuple[int, int]]:
    """Return ``(table_id, row_idx)`` pairs directly owned by ``action_row`` (including linked ``Option.REF_*``)."""
    owned: set[tuple[int, int]] = set()
    acts = frame.tables[Table.ACTIONS]
    options = frame.tables[Table.OPTIONS]
    if acts is None or not (0 <= action_row < len(acts)):
        return owned
    st = int(acts[action_row, ActionCol.SRC_TABLE])
    sr = int(acts[action_row, ActionCol.SRC_ROW])
    if st >= 0 and sr >= 0:
        owned.add((st, sr))
        if st == int(Table.OPTIONS) and options is not None and 0 <= sr < len(options):
            rt = int(options[sr, OptionCol.REF_TABLE])
            rr = int(options[sr, OptionCol.REF_ROW])
            if rt >= 0 and rr >= 0:
                owned.add((rt, rr))
    return owned


def _compute_val_dist_stats(v_logits: torch.Tensor | None, val_centers: torch.Tensor | None, scalar_val: float) -> dict[str, float]:
    """Compute exact mean, std, downside CVaR_20%, and upside CVaR_top20% from SpireNet's 51-bin HL-Gauss head."""
    if v_logits is None or val_centers is None:
        v = _finite(scalar_val, 0.0)
        return {"mean": v, "std": 0.0, "cvar_low": v, "cvar_high": v}
    probs = torch.softmax(v_logits.detach().float(), dim=-1).cpu().numpy()
    centers = val_centers.detach().float().cpu().numpy()
    mu = float(np.sum(probs * centers))
    var = float(np.sum(probs * ((centers - mu) ** 2)))
    sd = math.sqrt(max(0.0, var))
    q = 0.20
    rem, low_acc = q, 0.0
    for p_i, c_i in zip(probs.tolist(), centers.tolist()):
        take = min(rem, p_i)
        low_acc += take * c_i
        rem -= take
        if rem <= 1e-9:
            break
    rem, high_acc = q, 0.0
    for p_i, c_i in zip(reversed(probs.tolist()), reversed(centers.tolist())):
        take = min(rem, p_i)
        high_acc += take * c_i
        rem -= take
        if rem <= 1e-9:
            break
    return {
        "mean": _finite(mu, scalar_val),
        "std": _finite(sd, 0.0),
        "cvar_low": _finite(low_acc / q, mu),
        "cvar_high": _finite(high_acc / q, mu),
    }


def _synthesize_post_macro_frame(frame: Frame, vocab: Vocab, action_row: int) -> Frame | None:
    """Synthesize an exact deterministic 1-step post-choice ``Frame`` for Critic & ``val_dist`` evaluation."""
    acts = frame.tables[Table.ACTIONS]
    seats = frame.tables[Table.SEATS]
    if acts is None or seats is None or len(seats) == 0 or not (0 <= action_row < len(acts)):
        return None

    kind = int(frame.gvals[G.KIND])
    sub = int(frame.gvals[G.KIND_SUB])
    verb = int(acts[action_row, ActionCol.VERB])
    src_tbl = int(acts[action_row, ActionCol.SRC_TABLE])
    src_row = int(acts[action_row, ActionCol.SRC_ROW])

    cards = frame.tables[Table.CARDS]
    relics = frame.tables[Table.RELICS]
    potions = frame.tables[Table.POTIONS]
    options = frame.tables[Table.OPTIONS]

    # 1) CARD_REWARD: Pick card vs another card vs Skip
    if kind == int(Kind.CARD_REWARD) and cards is not None:
        c_edit = cards.copy()
        s_edit = seats.copy()
        picked_card = verb == int(Verb.PICK_OFFER_CARD) and src_tbl == int(Table.CARDS) and 0 <= src_row < len(c_edit)
        is_skip = verb == int(Verb.SKIP)
        if not picked_card and verb == int(Verb.CHOOSE_OPTION) and options is not None and 0 <= src_row < len(options):
            if int(options[src_row, OptionCol.KIND]) == int(OptionKind.CARD_REWARD_ALT):
                opt_key = _vocab_key(vocab, "card_reward_alt", int(options[src_row, OptionCol.KEY_ID])).upper()
                is_skip = opt_key == "SKIP"
        if not picked_card and not is_skip:
            return None

        for i in range(len(c_edit)):
            if int(c_edit[i, CardCol.ZONE]) == int(Zone.OFFER):
                if picked_card and i == src_row:
                    c_edit[i, CardCol.ZONE] = int(Zone.DECK)
                    c_edit[i, CardCol.POS] = -1
                    c_edit[i, CardCol.COUNT] = 1
                else:
                    c_edit[i, CardCol.ZONE] = int(Zone.NONE)
                    c_edit[i, CardCol.COUNT] = 0
                    c_edit[i, CardCol.CARD_ID] = 0
        if picked_card:
            s_edit[0, SeatCol.DECK_COUNT] = int(s_edit[0, SeatCol.DECK_COUNT]) + 1
        return patch_frame_inplace(
            frame,
            gvals_patch={G.KIND: int(Kind.REWARD), G.KIND_SUB: 0, G.CARD_REWARD_FLAGS: 0},
            v1_edits={Table.CARDS: c_edit, Table.SEATS: s_edit},
        )

    # 2) SHOP: Buy card / relic / potion vs Leave shop
    if kind == int(Kind.SHOP) and options is not None:
        if verb == int(Verb.PROCEED):
            return patch_frame_inplace(frame)
        if verb != int(Verb.CHOOSE_OPTION) or src_tbl != int(Table.OPTIONS) or not (0 <= src_row < len(options)):
            return None
        if int(options[src_row, OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY):
            return None
        ref_t = int(options[src_row, OptionCol.REF_TABLE])
        ref_r = int(options[src_row, OptionCol.REF_ROW])
        if ref_t not in (int(Table.CARDS), int(Table.RELICS), int(Table.POTIONS)):
            return None

        price = max(0, int(options[src_row, OptionCol.PRICE]))
        new_gold = max(0, int(seats[0, SeatCol.GOLD]) - price)
        s_edit = seats.copy()
        s_edit[0, SeatCol.GOLD] = new_gold

        o_edit = options.copy()
        o_edit[src_row, OptionCol.FLAGS] &= ~(int(OptionFlag.STOCKED) | int(OptionFlag.AFFORDABLE))
        for oi in range(len(o_edit)):
            if int(o_edit[oi, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY):
                if (int(o_edit[oi, OptionCol.FLAGS]) & int(OptionFlag.STOCKED)) != 0:
                    if int(o_edit[oi, OptionCol.PRICE]) > new_gold:
                        o_edit[oi, OptionCol.FLAGS] &= ~int(OptionFlag.AFFORDABLE)

        edits: dict[int, np.ndarray] = {Table.SEATS: s_edit, Table.OPTIONS: o_edit}
        if ref_t == int(Table.CARDS) and cards is not None and 0 <= ref_r < len(cards):
            c_edit = cards.copy()
            c_edit[ref_r, CardCol.ZONE] = int(Zone.DECK)
            c_edit[ref_r, CardCol.POS] = -1
            c_edit[ref_r, CardCol.COUNT] = 1
            s_edit[0, SeatCol.DECK_COUNT] = int(s_edit[0, SeatCol.DECK_COUNT]) + 1
            edits[Table.CARDS] = c_edit
        elif ref_t == int(Table.RELICS) and relics is not None and 0 <= ref_r < len(relics):
            r_edit = relics.copy()
            r_edit[ref_r, RelicCol.ZONE] = int(ItemZone.OWNED)
            edits[Table.RELICS] = r_edit
        elif ref_t == int(Table.POTIONS) and potions is not None and 0 <= ref_r < len(potions):
            p_edit = potions.copy()
            used_slots = {
                int(p_edit[pi, PotionCol.SLOT])
                for pi in range(len(p_edit))
                if int(p_edit[pi, PotionCol.ZONE]) == int(ItemZone.OWNED)
            }
            max_slots = max(1, int(seats[0, SeatCol.POTION_SLOTS]))
            free_slot = next((sl for sl in range(max_slots) if sl not in used_slots), 0)
            p_edit[ref_r, PotionCol.ZONE] = int(ItemZone.OWNED)
            p_edit[ref_r, PotionCol.SLOT] = free_slot
            edits[Table.POTIONS] = p_edit
        else:
            return None
        return patch_frame_inplace(frame, v1_edits=edits)

    # 3) CARD_SELECT (DECK_REMOVAL / DECK_UPGRADE — exact 1-card deterministic edit)
    if kind == int(Kind.CARD_SELECT) and cards is not None and sub in (
        int(CardSelectSub.DECK_REMOVAL),
        int(CardSelectSub.DECK_UPGRADE),
    ):
        if verb != int(Verb.SELECT_CARD) or src_tbl != int(Table.CARDS) or not (0 <= src_row < len(cards)):
            return None
        cid = int(cards[src_row, CardCol.CARD_ID])
        upg = int(cards[src_row, CardCol.UPGRADE_LEVEL])
        enc_id = int(cards[src_row, CardCol.ENCHANT_ID])
        deck_row = -1
        for ci in range(len(cards)):
            if (
                int(cards[ci, CardCol.ZONE]) == int(Zone.DECK)
                and int(cards[ci, CardCol.CARD_ID]) == cid
                and int(cards[ci, CardCol.UPGRADE_LEVEL]) == upg
                and int(cards[ci, CardCol.ENCHANT_ID]) == enc_id
                and int(cards[ci, CardCol.COUNT]) > 0
            ):
                deck_row = ci
                break
        if deck_row < 0:
            return None

        c_edit = cards.copy()
        s_edit = seats.copy()
        for ci in range(len(c_edit)):
            if int(c_edit[ci, CardCol.ZONE]) == int(Zone.CHOICE):
                c_edit[ci, CardCol.ZONE] = int(Zone.NONE)
                c_edit[ci, CardCol.COUNT] = 0
        if sub == int(CardSelectSub.DECK_REMOVAL):
            rem = int(c_edit[deck_row, CardCol.COUNT]) - 1
            c_edit[deck_row, CardCol.COUNT] = max(0, rem)
            if rem <= 0:
                c_edit[deck_row, CardCol.ZONE] = int(Zone.NONE)
                c_edit[deck_row, CardCol.CARD_ID] = 0
            s_edit[0, SeatCol.DECK_COUNT] = max(0, int(s_edit[0, SeatCol.DECK_COUNT]) - 1)
        else:
            if int(c_edit[deck_row, CardCol.COUNT]) == 1:
                c_edit[deck_row, CardCol.UPGRADE_LEVEL] += 1
            else:
                c_edit[deck_row, CardCol.COUNT] -= 1
                c_edit[src_row] = cards[deck_row]
                c_edit[src_row, CardCol.ZONE] = int(Zone.DECK)
                c_edit[src_row, CardCol.POS] = -1
                c_edit[src_row, CardCol.COUNT] = 1
                c_edit[src_row, CardCol.UPGRADE_LEVEL] = upg + 1
        return patch_frame_inplace(
            frame,
            gvals_patch={G.KIND: int(Kind.REWARD), G.KIND_SUB: 0},
            v1_edits={Table.CARDS: c_edit, Table.SEATS: s_edit},
        )

    # 4) REWARD / TREASURE Relic Offer pickup (when Relic rows exist in ItemZone.OFFER)
    if kind in (int(Kind.REWARD), int(Kind.TREASURE)) and options is not None and relics is not None:
        if verb == int(Verb.CHOOSE_OPTION) and src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(options):
            ref_t = int(options[src_row, OptionCol.REF_TABLE])
            ref_r = int(options[src_row, OptionCol.REF_ROW])
            if ref_t == int(Table.RELICS) and 0 <= ref_r < len(relics):
                r_edit = relics.copy()
                r_edit[ref_r, RelicCol.ZONE] = int(ItemZone.OWNED)
                o_edit = options.copy()
                o_edit[src_row, OptionCol.FLAGS] |= int(OptionFlag.LOCKED)
                return patch_frame_inplace(frame, v1_edits={Table.RELICS: r_edit, Table.OPTIONS: o_edit})

    return None


def _select_competitive_rows(
    legal_rows: Sequence[int],
    probs_by_row: Mapping[int, float],
    frame: Frame,
    top_row: int,
    alt_row: int,
    requested_rows: Sequence[int] | None,
) -> tuple[list[int], int]:
    """Select 1 to 3 competitive action rows (merging duplicate semantic signatures) plus primary ``alt_row``."""
    sig_groups: list[tuple[tuple[int, ...], int, float]] = []
    sig_to_idx: dict[tuple[int, ...], int] = {}
    ordered_input = list(legal_rows)
    if 0 <= top_row < frame.n_actions and top_row in probs_by_row:
        ordered_input = [top_row] + [r for r in ordered_input if r != top_row]

    for r in ordered_input:
        sig = _action_semantic_sig(frame, r)
        p = float(probs_by_row.get(r, 0.0))
        if sig in sig_to_idx:
            gi = sig_to_idx[sig]
            s0, r0, p0 = sig_groups[gi]
            sig_groups[gi] = (s0, r0, p0 + p)
        else:
            sig_to_idx[sig] = len(sig_groups)
            sig_groups.append((sig, r, p))

    if not sig_groups:
        return ([], -1)

    sig_groups.sort(key=lambda item: (0 if item[1] == top_row else 1, -item[2], item[1]))
    lead_row = sig_groups[0][1]
    lead_prob = sig_groups[0][2]

    if 0 <= alt_row < frame.n_actions and alt_row != lead_row and alt_row in probs_by_row:
        eff_alt = alt_row
    else:
        eff_alt = sig_groups[1][1] if len(sig_groups) > 1 else -1

    if requested_rows:
        valid_req: list[int] = []
        seen_sigs: set[tuple[int, ...]] = set()
        for rr in requested_rows:
            r_i = int(rr)
            if 0 <= r_i < frame.n_actions and r_i in probs_by_row:
                sg = _action_semantic_sig(frame, r_i)
                if sg not in seen_sigs:
                    seen_sigs.add(sg)
                    valid_req.append(r_i)
            if len(valid_req) >= MAX_COMPETITIVE_CANDIDATES:
                break
        if valid_req:
            return (valid_req, eff_alt)

    chosen = [lead_row]
    for _, r_k, p_k in sig_groups[1:MAX_COMPETITIVE_CANDIDATES]:
        if p_k >= CLOSE_CANDIDATE_MIN_PROB:
            chosen.append(r_k)
    return (chosen, eff_alt)


def _build_full_network_entity_probes(
    frame: Frame,
    vocab: Vocab,
    catalog: Catalog | None,
) -> list[dict[str, Any]]:
    """Build exact schema-valid ``patch_frame_inplace`` counterfactual frames for board & deck entities.

    Evaluating ``net._forward`` on these frames exercises 100% of SpireNet's architecture (all 15+
    domain feature modules, static priors, child pooling, all Self-Attention blocks, and ``act_score``),
    eliminating partial-pathway sign inversions when Self-Attention acts as a residual correction on
    pre-Transformer domain modules.
    """
    in_combat = bool(frame.gvals[G.IN_COMBAT]) or int(frame.gvals[G.KIND]) == int(Kind.COMBAT)
    seats_tbl = frame.tables[Table.SEATS]
    cards_tbl = frame.tables[Table.CARDS]
    vars_tbl = frame.tables[Table.VARS]
    creatures_tbl = frame.tables[Table.CREATURES]
    powers_tbl = frame.tables[Table.POWERS]
    intents_tbl = frame.tables[Table.INTENTS]
    relics_tbl = frame.tables[Table.RELICS]
    potions_tbl = frame.tables[Table.POTIONS]
    orbs_tbl = frame.tables[Table.ORBS]
    acts_tbl = frame.tables[Table.ACTIONS]

    def _actions_using(table_id: int, rows: set[int]) -> set[int]:
        out_a: set[int] = set()
        if acts_tbl is None:
            return out_a
        for ai in range(len(acts_tbl)):
            if int(acts_tbl[ai, ActionCol.SRC_TABLE]) == table_id and int(acts_tbl[ai, ActionCol.SRC_ROW]) in rows:
                out_a.add(ai)
        return out_a

    def _zero_owned_vars(owner_table: int, owner_rows: set[int]) -> np.ndarray | None:
        if vars_tbl is None or len(vars_tbl) == 0:
            return None
        hits = [
            vi
            for vi in range(len(vars_tbl))
            if int(vars_tbl[vi, VarCol.OWNER_TABLE]) == owner_table and int(vars_tbl[vi, VarCol.OWNER_ROW]) in owner_rows
        ]
        if not hits:
            return None
        v_e = vars_tbl.copy()
        for vi in hits:
            v_e[vi, VarCol.VAR_ID] = 0
            v_e[vi, VarCol.SHOWN] = 0
            v_e[vi, VarCol.BASE] = 0
            v_e[vi, VarCol.ENCHANTED] = 0
        return v_e

    probes: list[dict[str, Any]] = []

    # 1. Combat Powers (player buffs/debuffs & enemy buffs/debuffs, synced with hand VARS.SHOWN)
    if in_combat and powers_tbl is not None and len(powers_tbl) > 0:
        for pi in range(len(powers_tbl)):
            pvid = int(powers_tbl[pi, PowerCol.POWER_ID])
            if pvid <= 1:
                continue
            pkey = _vocab_key(vocab, "power", pvid)
            if pkey.startswith("#"):
                continue
            owner_cr = int(powers_tbl[pi, PowerCol.OWNER_ROW])
            amt = int(powers_tbl[pi, PowerCol.AMOUNT])
            is_player = True
            if creatures_tbl is not None and 0 <= owner_cr < len(creatures_tbl):
                is_player = int(creatures_tbl[owner_cr, CreatureCol.KIND]) != int(CreatureKind.ENEMY)

            pw_e = powers_tbl.copy()
            pw_e[pi, PowerCol.POWER_ID] = 0
            pw_e[pi, PowerCol.AMOUNT] = 0
            edits: dict[int, np.ndarray] = {Table.POWERS: pw_e}

            if vars_tbl is not None and len(vars_tbl) > 0:
                v_e: np.ndarray | None = None
                p_up = pkey.upper()
                for vi in range(len(vars_tbl)):
                    ot = int(vars_tbl[vi, VarCol.OWNER_TABLE])
                    orow = int(vars_tbl[vi, VarCol.OWNER_ROW])
                    if ot == int(Table.POWERS) and orow == pi:
                        if v_e is None:
                            v_e = vars_tbl.copy()
                        v_e[vi, VarCol.VAR_ID] = 0
                        v_e[vi, VarCol.SHOWN] = 0
                    elif ot == int(Table.CARDS) and cards_tbl is not None and 0 <= orow < len(cards_tbl):
                        if int(cards_tbl[orow, CardCol.ZONE]) != int(Zone.HAND):
                            continue
                        vname = _vocab_key(vocab, "var_name", int(vars_tbl[vi, VarCol.VAR_ID])).upper()
                        shown = int(vars_tbl[vi, VarCol.SHOWN])
                        base = int(vars_tbl[vi, VarCol.BASE])
                        tgt_cr = int(vars_tbl[vi, VarCol.TARGET_ROW])
                        new_shown = shown
                        if "DAMAGE" in vname:
                            if is_player and p_up in ("STRENGTH_POWER", "VIGOR_POWER") and amt != 0:
                                new_shown = max(0, shown - amt)
                            elif is_player and p_up == "WEAK_POWER" and shown < base:
                                new_shown = base
                            elif (not is_player) and p_up == "VULNERABLE_POWER" and tgt_cr in (-1, owner_cr) and shown > base:
                                new_shown = max(base, (shown * 2) // 3)
                        elif "BLOCK" in vname:
                            if is_player and p_up == "DEXTERITY_POWER" and amt != 0:
                                new_shown = max(0, shown - amt)
                            elif is_player and p_up == "FRAIL_POWER" and shown < base:
                                new_shown = base
                        if new_shown != shown:
                            if v_e is None:
                                v_e = vars_tbl.copy()
                            v_e[vi, VarCol.SHOWN] = new_shown
                if v_e is not None:
                    edits[Table.VARS] = v_e

            probes.append(
                {
                    "meta": {"kind": "power", "key": pkey, "is_player": is_player, "amount": amt},
                    "frame": patch_frame_inplace(frame, v1_edits=edits),
                    "table_sources": {(int(Table.POWERS), pi)},
                    "card_id": 0,
                    "owned_actions": set(),
                    "query_ref": (int(Table.CREATURES), owner_cr),
                    "priority": 100,
                }
            )

    # 2. Combat Enemy Intents (synced with TurnCol.INCOMING & FoeCol.INCOMING_FROM)
    if in_combat and intents_tbl is not None and len(intents_tbl) > 0:
        for ii in range(len(intents_tbl)):
            itype = int(intents_tbl[ii, IntentCol.INTENT_TYPE])
            dmg = max(0, int(intents_tbl[ii, IntentCol.DMG_SEAT0]))
            hits = max(1, int(intents_tbl[ii, IntentCol.HITS]))
            if itype <= 0 and dmg <= 0:
                continue
            owner_cr = int(intents_tbl[ii, IntentCol.OWNER_ROW])
            mkey = "ENEMY"
            if creatures_tbl is not None and 0 <= owner_cr < len(creatures_tbl):
                mkey = _vocab_key(vocab, "monster", int(creatures_tbl[owner_cr, CreatureCol.MODEL_ID]))

            in_e = intents_tbl.copy()
            in_e[ii, IntentCol.INTENT_TYPE] = 0
            in_e[ii, IntentCol.HITS] = 0
            in_e[ii, IntentCol.DMG_SEAT0] = 0
            in_e[ii, IntentCol.FLAGS] = 0

            inc_delta = dmg * hits
            t_edit: np.ndarray | None = None
            f_edit: np.ndarray | None = None
            if inc_delta > 0 and frame.turn is not None and len(frame.turn) > 0:
                t_edit = frame.turn.copy()
                new_inc = max(0, int(t_edit[0, TurnCol.INCOMING]) - inc_delta)
                t_edit[0, TurnCol.INCOMING] = new_inc
                hp_now = int(t_edit[0, TurnCol.HP])
                end_blk = int(t_edit[0, TurnCol.END_BLOCK])
                blk_reach = int(t_edit[0, TurnCol.BLOCK_REACHABLE])
                loss_now = max(0, new_inc - end_blk)
                loss_min = max(0, new_inc - blk_reach)
                t_edit[0, TurnCol.HP_LOSS_NOW] = loss_now
                t_edit[0, TurnCol.HP_LOSS_MIN] = loss_min
                if loss_now < hp_now:
                    t_edit[0, TurnCol.FLAGS] &= ~int(TurnFlag.LETHAL_NOW)
                if loss_min < hp_now:
                    t_edit[0, TurnCol.FLAGS] &= ~int(TurnFlag.LETHAL_UNAVOIDABLE)
            if inc_delta > 0 and frame.foe is not None and len(frame.foe) > 0:
                f_edit = frame.foe.copy()
                for fi in range(len(f_edit)):
                    if int(f_edit[fi, FoeCol.OWNER_ROW]) == owner_cr:
                        f_edit[fi, FoeCol.INCOMING_FROM] = max(0, int(f_edit[fi, FoeCol.INCOMING_FROM]) - inc_delta)

            probes.append(
                {
                    "meta": {"kind": "intent", "key": mkey, "dmg": dmg, "hits": hits},
                    "frame": patch_frame_inplace(frame, v1_edits={Table.INTENTS: in_e}, turn_edit=t_edit, foe_edit=f_edit),
                    "table_sources": {(int(Table.INTENTS), ii)},
                    "card_id": 0,
                    "owned_actions": set(),
                    "query_ref": (int(Table.CREATURES), owner_cr),
                    "priority": 95,
                }
            )

    # 3. Owned Active Relics (excluding 6 default Floor-1 starters and spent one-time "Upon pickup" badges)
    if relics_tbl is not None and len(relics_tbl) > 0:
        for ri in range(len(relics_tbl)):
            if int(relics_tbl[ri, RelicCol.ZONE]) != int(ItemZone.OWNED):
                continue
            rflags = int(relics_tbl[ri, RelicCol.FLAGS])
            if (rflags & (int(RelicFlag.USED_UP) | int(RelicFlag.MELTED))) != 0:
                continue
            rvid = int(relics_tbl[ri, RelicCol.RELIC_ID])
            if rvid <= 1:
                continue
            rkey = _vocab_key(vocab, "relic", rvid)
            if rkey.startswith("#") or rkey.upper() in _DEFAULT_STARTER_RELICS or _is_spent_pickup_relic(rkey, catalog, rvid):
                continue

            r_e = relics_tbl.copy()
            r_e[ri, RelicCol.ZONE] = 0
            r_e[ri, RelicCol.RELIC_ID] = 0
            r_e[ri, RelicCol.COUNTER] = 0
            r_e[ri, RelicCol.FLAGS] = int(RelicFlag.USED_UP)
            edits = {Table.RELICS: r_e}
            v_e = _zero_owned_vars(int(Table.RELICS), {ri})
            if v_e is not None:
                edits[Table.VARS] = v_e

            probes.append(
                {
                    "meta": {"kind": "relic", "key": rkey, "counter": max(0, int(relics_tbl[ri, RelicCol.COUNTER]))},
                    "frame": patch_frame_inplace(frame, v1_edits=edits),
                    "table_sources": {(int(Table.RELICS), ri)},
                    "card_id": 0,
                    "owned_actions": set(),
                    "query_ref": (int(Table.RELICS), ri),
                    "priority": 90,
                }
            )

    # 4. Context Cards (Deck out of combat; Hand + Draw/Discard in combat)
    if cards_tbl is not None and len(cards_tbl) > 0:
        grouped_cards: dict[tuple[str, int], dict[str, Any]] = {}
        for ci in range(len(cards_tbl)):
            z = int(cards_tbl[ci, CardCol.ZONE])
            if in_combat:
                if z == int(Zone.HAND):
                    fkind = "hand_card"
                elif z in (int(Zone.DRAW), int(Zone.DISCARD)):
                    fkind = "pile_card"
                else:
                    continue
            else:
                if z != int(Zone.DECK):
                    continue
                fkind = "deck_card"

            cid_v = int(cards_tbl[ci, CardCol.CARD_ID])
            if cid_v <= 1:
                continue
            ckey = _vocab_key(vocab, "card", cid_v)
            if ckey.startswith("#"):
                continue
            upg = int(cards_tbl[ci, CardCol.UPGRADE_LEVEL]) > 0
            ench = int(cards_tbl[ci, CardCol.ENCHANT_ID]) > 0
            cnt = max(1, int(cards_tbl[ci, CardCol.COUNT]))

            if fkind in ("deck_card", "pile_card") and not upg and not ench and (
                _is_basic_starter_key(ckey) or _is_curse_or_status_card(ckey, catalog, cid_v)
            ):
                continue
            if fkind == "hand_card" and not upg and not ench and (
                _is_vanilla_strike_defend(ckey) or _is_curse_or_status_card(ckey, catalog, cid_v)
            ):
                continue

            g_key = (fkind, cid_v, upg)
            if g_key not in grouped_cards:
                grouped_cards[g_key] = {
                    "meta": {"kind": fkind, "key": ckey, "upgraded": upg, "count": cnt},
                    "rows": [ci],
                    "zones": [(z, cnt)],
                    "card_id": cid_v,
                }
            else:
                ge = grouped_cards[g_key]
                ge["meta"]["upgraded"] = bool(ge["meta"]["upgraded"] or upg)
                ge["meta"]["count"] = int(ge["meta"]["count"]) + cnt
                ge["rows"].append(ci)
                ge["zones"].append((z, cnt))

        for ge in grouped_cards.values():
            row_set = set(ge["rows"])
            c_e = cards_tbl.copy()
            for ci in ge["rows"]:
                c_e[ci, CardCol.ZONE] = int(Zone.NONE)
                c_e[ci, CardCol.COUNT] = 0
                c_e[ci, CardCol.CARD_ID] = 0
                c_e[ci, CardCol.UPGRADE_LEVEL] = 0
                c_e[ci, CardCol.HAND_FLAGS] = 0
            edits = {Table.CARDS: c_e}
            if seats_tbl is not None and len(seats_tbl) > 0:
                s_e = seats_tbl.copy()
                for z_i, cnt_i in ge["zones"]:
                    if z_i == int(Zone.DECK):
                        s_e[0, SeatCol.DECK_COUNT] = max(0, int(s_e[0, SeatCol.DECK_COUNT]) - cnt_i)
                    elif z_i == int(Zone.HAND):
                        s_e[0, SeatCol.HAND_COUNT] = max(0, int(s_e[0, SeatCol.HAND_COUNT]) - cnt_i)
                    elif z_i == int(Zone.DRAW):
                        s_e[0, SeatCol.DRAW_COUNT] = max(0, int(s_e[0, SeatCol.DRAW_COUNT]) - cnt_i)
                    elif z_i == int(Zone.DISCARD):
                        s_e[0, SeatCol.DISCARD_COUNT] = max(0, int(s_e[0, SeatCol.DISCARD_COUNT]) - cnt_i)
                edits[Table.SEATS] = s_e
            v_e = _zero_owned_vars(int(Table.CARDS), row_set)
            if v_e is not None:
                edits[Table.VARS] = v_e

            fkind = ge["meta"]["kind"]
            prio = (82 if fkind == "hand_card" else 72) + min(10, int(ge["meta"]["count"]) * 2 + int(ge["meta"]["upgraded"]))
            probes.append(
                {
                    "meta": ge["meta"],
                    "frame": patch_frame_inplace(frame, v1_edits=edits),
                    "table_sources": {(int(Table.CARDS), ci) for ci in ge["rows"]},
                    "card_id": int(ge["card_id"]),
                    "owned_actions": _actions_using(int(Table.CARDS), row_set),
                    "query_ref": (int(Table.CARDS), ge["rows"][0]),
                    "priority": prio,
                }
            )

    # 5. Channeled Orbs (in combat) & Owned Potions & Act Boss Profile (out of combat)
    if in_combat and orbs_tbl is not None and len(orbs_tbl) > 0:
        orb_groups: dict[int, list[int]] = {}
        for oi in range(len(orbs_tbl)):
            ovid = int(orbs_tbl[oi, OrbCol.ORB_ID])
            if ovid > 1 and not _vocab_key(vocab, "orb", ovid).startswith("#"):
                orb_groups.setdefault(ovid, []).append(oi)
        for ovid, rows_o in orb_groups.items():
            o_e = orbs_tbl.copy()
            for oi in rows_o:
                o_e[oi, OrbCol.ORB_ID] = 0
                o_e[oi, OrbCol.PASSIVE] = 0
                o_e[oi, OrbCol.EVOKE] = 0
            probes.append(
                {
                    "meta": {"kind": "orb", "key": _vocab_key(vocab, "orb", ovid), "count": len(rows_o)},
                    "frame": patch_frame_inplace(frame, v1_edits={Table.ORBS: o_e}),
                    "table_sources": {(int(Table.ORBS), oi) for oi in rows_o},
                    "card_id": 0,
                    "owned_actions": set(),
                    "query_ref": (int(Table.ORBS), rows_o[0]),
                    "priority": 85,
                }
            )

    if potions_tbl is not None and len(potions_tbl) > 0:
        pot_groups: dict[int, list[int]] = {}
        for pti in range(len(potions_tbl)):
            if int(potions_tbl[pti, PotionCol.ZONE]) != int(ItemZone.OWNED):
                continue
            pvid = int(potions_tbl[pti, PotionCol.POTION_ID])
            if pvid > 1 and not _vocab_key(vocab, "potion", pvid).startswith("#"):
                pot_groups.setdefault(pvid, []).append(pti)
        for pvid, rows_p in pot_groups.items():
            row_set = set(rows_p)
            p_e = potions_tbl.copy()
            for pti in rows_p:
                p_e[pti, PotionCol.ZONE] = 0
                p_e[pti, PotionCol.POTION_ID] = 0
            edits = {Table.POTIONS: p_e}
            v_e = _zero_owned_vars(int(Table.POTIONS), row_set)
            if v_e is not None:
                edits[Table.VARS] = v_e
            probes.append(
                {
                    "meta": {"kind": "potion", "key": _vocab_key(vocab, "potion", pvid), "count": len(rows_p)},
                    "frame": patch_frame_inplace(frame, v1_edits=edits),
                    "table_sources": {(int(Table.POTIONS), pti) for pti in rows_p},
                    "card_id": 0,
                    "owned_actions": _actions_using(int(Table.POTIONS), row_set),
                    "query_ref": (int(Table.POTIONS), rows_p[0]),
                    "priority": 60,
                }
            )

    boss_vid = int(frame.gvals[G.BOSS_ENCOUNTER]) if G.BOSS_ENCOUNTER < len(frame.gvals) else 0
    if not in_combat and boss_vid > 1:
        bkey = _vocab_key(vocab, "encounter", boss_vid)
        if not bkey.startswith("#"):
            probes.append(
                {
                    "meta": {"kind": "boss", "key": bkey},
                    "frame": patch_frame_inplace(frame, gvals_patch={G.BOSS_ENCOUNTER: 0}),
                    "table_sources": set(),
                    "card_id": 0,
                    "owned_actions": set(),
                    "query_ref": (-1, 0),
                    "priority": 65,
                }
            )

    # 6. Player Current HP vs 60% Midpoint Reference HP (never extreme 1 HP; only probed when notably high or low)
    if seats_tbl is not None and len(seats_tbl) > 0:
        cur_hp = int(seats_tbl[0, SeatCol.HP])
        max_hp = int(seats_tbl[0, SeatCol.MAX_HP])
        if max_hp > 1 and cur_hp > 0:
            ref_hp = max(1, min(max_hp, int(round(0.60 * max_hp))))
            if abs(cur_hp - ref_hp) >= max(5, int(round(0.08 * max_hp))):
                s_hp = seats_tbl.copy()
                s_hp[0, SeatCol.HP] = ref_hp
                hp_edits: dict[int, np.ndarray] = {Table.SEATS: s_hp}
                p_cr_row = int(seats_tbl[0, SeatCol.CREATURE_ROW])
                if creatures_tbl is not None and len(creatures_tbl) > 0:
                    if not (0 <= p_cr_row < len(creatures_tbl)):
                        p_cr_row = next(
                            (
                                ci_r
                                for ci_r in range(len(creatures_tbl))
                                if int(creatures_tbl[ci_r, CreatureCol.KIND]) == int(CreatureKind.PLAYER)
                                and int(creatures_tbl[ci_r, CreatureCol.SEAT]) == 0
                            ),
                            -1,
                        )
                    if 0 <= p_cr_row < len(creatures_tbl):
                        cr_hp = creatures_tbl.copy()
                        cr_hp[p_cr_row, CreatureCol.HP] = ref_hp
                        if int(cr_hp[p_cr_row, CreatureCol.HP_DISPLAY]) > 0:
                            cr_hp[p_cr_row, CreatureCol.HP_DISPLAY] = ref_hp
                        hp_edits[Table.CREATURES] = cr_hp
                t_hp: np.ndarray | None = None
                if in_combat and frame.turn is not None and len(frame.turn) > 0:
                    t_hp = frame.turn.copy()
                    t_hp[0, TurnCol.HP] = ref_hp
                    loss_now = int(t_hp[0, TurnCol.HP_LOSS_NOW])
                    loss_min = int(t_hp[0, TurnCol.HP_LOSS_MIN])
                    if loss_now >= ref_hp:
                        t_hp[0, TurnCol.FLAGS] |= int(TurnFlag.LETHAL_NOW)
                    else:
                        t_hp[0, TurnCol.FLAGS] &= ~int(TurnFlag.LETHAL_NOW)
                    if loss_min >= ref_hp:
                        t_hp[0, TurnCol.FLAGS] |= int(TurnFlag.LETHAL_UNAVOIDABLE)
                    else:
                        t_hp[0, TurnCol.FLAGS] &= ~int(TurnFlag.LETHAL_UNAVOIDABLE)
                probes.append(
                    {
                        "meta": {"kind": "hp", "key": f"{cur_hp}/{max_hp}", "hp": cur_hp, "max_hp": max_hp},
                        "frame": patch_frame_inplace(frame, v1_edits=hp_edits, turn_edit=t_hp),
                        "table_sources": set(),
                        "card_id": 0,
                        "owned_actions": set(),
                        "query_ref": (int(Table.CREATURES), p_cr_row) if p_cr_row >= 0 else (-1, 0),
                        "priority": 88,
                    }
                )

    return probes


def _rank_entity_factors(
    *,
    frame: Frame,
    vocab: Vocab,
    catalog: Catalog | None,
    probes: Sequence[dict[str, Any]],
    z_all: np.ndarray,
    legal_rows: Sequence[int],
    table_row_to_drow: Mapping[tuple[int, int], int],
    attn_mean: np.ndarray | None,
    attn_peak: np.ndarray | None,
    r: int,
    ref: int,
    is_primary: bool,
    src_drow_r: int,
    tgt_drow_r: int,
    max_factors: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank entities by exact full-network median-centered log-odds impact on ``r`` vs ``ref``.

    Sign convention is 100% direct and consistent for every candidate row ``r``:
      * ``boosts_pick`` (``+``): Entity raised ``r`` above the median legal action AND widened ``z_r - z_ref``.
      * ``hurts_pick`` (``-``): Entity directly lowered runner-up ``r`` below the median legal action AND hurt ``z_r - z_ref``.
      * ``penalizes_alt`` (``[rival] -X ← entity``): Only on ``#1`` when ``#1`` has no direct ``boosts_pick``,
        showing why ``#2`` was rejected (e.g., removing a synergy card vs removing a Curse).
    """
    if not probes or z_all.shape[0] < 1 + len(probes):
        return ([], [])

    owned_r = _action_owned_sources(frame, r)
    owned_ref = _action_owned_sources(frame, ref)
    protected = owned_r | owned_ref

    kind = int(frame.gvals[G.KIND])
    sub = int(frame.gvals[G.KIND_SUB])
    r_cid, _ = _inspect_choice_card(frame, vocab, r)
    ref_cid, _ = _inspect_choice_card(frame, vocab, ref)

    is_rest_heal = False
    if kind == int(Kind.REST):
        acts = frame.tables[Table.ACTIONS]
        options = frame.tables[Table.OPTIONS]
        if acts is not None and options is not None and 0 <= r < len(acts):
            if int(acts[r, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                sr = int(acts[r, ActionCol.SRC_ROW])
                if 0 <= sr < len(options) and int(options[sr, OptionCol.KIND]) == int(OptionKind.REST_OPTION):
                    is_rest_heal = _vocab_key(vocab, "rest_option", int(options[sr, OptionCol.KEY_ID])).upper() == "HEAL"

    is_removing_curse = False
    if kind == int(Kind.CARD_SELECT) and sub == int(CardSelectSub.DECK_REMOVAL) and r_cid > 0:
        is_removing_curse = _is_curse_or_status_card(_vocab_key(vocab, "card", r_cid), catalog, r_cid)

    queries = [0]
    if attn_mean is not None and 2 < attn_mean.shape[0]:
        queries.append(2)
    if attn_mean is not None and 0 <= src_drow_r < attn_mean.shape[0]:
        queries.append(src_drow_r)
    if attn_mean is not None and 0 <= tgt_drow_r < attn_mean.shape[0]:
        queries.append(tgt_drow_r)

    def _probe_attn(q_ref: tuple[int, int]) -> tuple[float, float]:
        if attn_mean is None:
            return (0.0, 0.0)
        dr = 0 if q_ref[0] < 0 else table_row_to_drow.get(q_ref, -1)
        if not (0 <= dr < attn_mean.shape[1]):
            return (0.0, 0.0)
        m_v = float(np.mean([attn_mean[q, dr] for q in queries]))
        p_v = float(max(attn_peak[q, dr] for q in queries)) if attn_peak is not None else m_v
        return (m_v, p_v)

    candidates_out: list[dict[str, Any]] = []
    all_probes_out: list[dict[str, Any]] = []
    for p_idx, pr in enumerate(probes):
        if pr["table_sources"] & protected or r in pr["owned_actions"] or ref in pr["owned_actions"]:
            continue
        if kind == int(Kind.CARD_SELECT) and pr["card_id"] > 0 and pr["card_id"] in (r_cid, ref_cid):
            continue
        meta = pr["meta"]
        fkind = str(meta.get("kind") or "")
        if is_rest_heal and fkind == "deck_card":
            continue

        other_legal = [a for a in legal_rows if a not in pr["owned_actions"]]
        if len(other_legal) < 2:
            continue

        z0_med = float(np.median(z_all[0, other_legal]))
        zp_med = float(np.median(z_all[1 + p_idx, other_legal]))
        dz_pick = float((z_all[0, r] - z0_med) - (z_all[1 + p_idx, r] - zp_med))
        dz_rival = float((z_all[0, ref] - z0_med) - (z_all[1 + p_idx, ref] - zp_med))
        imp = dz_pick - dz_rival
        if not (math.isfinite(dz_pick) and math.isfinite(dz_rival) and math.isfinite(imp)):
            continue

        a_mean, a_peak = _probe_attn(pr["query_ref"])
        if abs(imp) >= 0.03 or a_peak >= 0.08:
            p_entry = dict(meta)
            p_entry.update(
                {
                    "weight": _finite(round(dz_pick, 4)),
                    "rival_weight": _finite(round(dz_rival, 4)),
                    "impact": _finite(round(imp, 4)),
                    "attn": _finite(round(a_mean, 4)),
                    "attn_peak": _finite(round(a_peak, 4)),
                    "_detail_key": abs(imp) + 0.12 * a_peak + 0.25 * a_mean,
                }
            )
            all_probes_out.append(p_entry)

        min_self_rise = max(MIN_BOOST_SELF_RISE, MIN_BOOST_SELF_SHARE * imp)
        is_boost = (not is_removing_curse) and (
            (
                is_primary
                and dz_pick >= min_self_rise
                and (imp >= MIN_BOOST_IMPACT or (imp >= MIN_HIGH_ATTN_IMPACT and a_peak >= HIGH_ATTN_PEAK_MIN))
            )
            or ((not is_primary) and imp >= 0.12)
        )
        is_hurt = (
            (not is_primary)
            and (not is_boost)
            and imp <= -0.22
        )
        is_pen = (
            is_primary
            and (not is_boost)
            and dz_rival <= -MIN_RIVAL_PENALTY
            and imp >= MIN_PENALTY_IMPACT
        )
        if not (is_boost or is_hurt or is_pen):
            continue

        role = "boosts_pick" if is_boost else ("hurts_pick" if is_hurt else "penalizes_alt")
        mag = abs(imp)
        entry = dict(meta)
        entry.update(
            {
                "weight": _finite(round(dz_pick, 4)),
                "rival_weight": _finite(round(dz_rival, 4)),
                "impact": _finite(round(imp, 4)),
                "attn": _finite(round(a_mean, 4)),
                "attn_peak": _finite(round(a_peak, 4)),
                "role": role,
                "_mag": mag,
                "_rank_key": mag + (0.08 * abs(dz_pick)) + 0.05 * a_peak,
            }
        )
        candidates_out.append(entry)

    # Sort meaningful positive (+) score-margin contributors first, then meaningful negative (-),
    # keeping near-zero (< 0.10) items at the bottom so tiny +0.01 noise never jumps above -1.03.
    all_probes_out.sort(
        key=lambda item: (
            0 if float(item["impact"]) >= 0.10 else (1 if float(item["impact"]) <= -0.10 else 2),
            -float(item["_detail_key"]),
        )
    )
    detail_cap = 5 if is_primary else 3
    top_probes = [{k: v for k, v in p.items() if not k.startswith("_")} for p in all_probes_out[:detail_cap]]

    if not candidates_out:
        return ([], top_probes)

    candidates_out.sort(key=lambda item: (-float(item["_rank_key"]), -float(item["_mag"])))
    lead_mag = float(candidates_out[0]["_mag"])
    kept: list[dict[str, Any]] = []
    for ent in candidates_out:
        if len(kept) >= max(1, int(max_factors)):
            break
        if float(ent["_mag"]) >= ENTITY_COMPARABLE_RATIO * lead_mag:
            kept.append({k: v for k, v in ent.items() if not k.startswith("_")})
    return (kept, top_probes)


def _build_stripped_base_frame(
    frame: Frame,
    vocab: Vocab,
    probes: Sequence[dict[str, Any]],
    keep_action_rows: set[int],
) -> Frame | None:
    """Build one bare-context baseline ``Frame`` stripping all external probed entities not owned by ``keep_action_rows``."""
    if not probes:
        return None
    protected_src: set[tuple[int, int]] = set()
    protected_cids: set[int] = set()
    kind = int(frame.gvals[G.KIND])
    for ar in keep_action_rows:
        protected_src |= _action_owned_sources(frame, ar)
        if kind == int(Kind.CARD_SELECT):
            cid_a, _ = _inspect_choice_card(frame, vocab, ar)
            if cid_a > 0:
                protected_cids.add(cid_a)

    strip_probes = [
        pr
        for pr in probes
        if pr["meta"].get("kind") != "hp"
        and not (pr["table_sources"] & protected_src)
        and not (pr["owned_actions"] & keep_action_rows)
        and not (kind == int(Kind.CARD_SELECT) and pr["card_id"] > 0 and pr["card_id"] in protected_cids)
    ]
    if not strip_probes:
        return None

    v1_edits: dict[int, np.ndarray] = {}
    g_patch: dict[int, int] = {}
    t_edit: np.ndarray | None = None
    f_edit: np.ndarray | None = None

    for pr in strip_probes:
        pf: Frame = pr["frame"]
        if int(pf.gvals[G.BOSS_ENCOUNTER]) != int(frame.gvals[G.BOSS_ENCOUNTER]):
            g_patch[G.BOSS_ENCOUNTER] = 0
        for tid in (Table.POWERS, Table.INTENTS, Table.RELICS, Table.CARDS, Table.ORBS, Table.POTIONS, Table.VARS):
            orig_t = frame.tables[tid]
            sub_t = pf.tables[tid]
            if orig_t is None or sub_t is None or np.array_equal(orig_t, sub_t):
                continue
            cur_t = v1_edits.get(int(tid))
            if cur_t is None:
                v1_edits[int(tid)] = sub_t.copy()
            else:
                diff_mask = sub_t != orig_t
                cur_t[diff_mask] = sub_t[diff_mask]
        if pf.turn is not None and frame.turn is not None and not np.array_equal(pf.turn, frame.turn):
            if t_edit is None:
                t_edit = frame.turn.copy()
            inc_drop = int(frame.turn[0, TurnCol.INCOMING]) - int(pf.turn[0, TurnCol.INCOMING])
            new_inc = max(0, int(t_edit[0, TurnCol.INCOMING]) - max(0, inc_drop))
            t_edit[0, TurnCol.INCOMING] = new_inc
            t_edit[0, TurnCol.HP_LOSS_NOW] = max(0, new_inc - int(t_edit[0, TurnCol.END_BLOCK]))
            t_edit[0, TurnCol.HP_LOSS_MIN] = max(0, new_inc - int(t_edit[0, TurnCol.BLOCK_REACHABLE]))
        if pf.foe is not None and frame.foe is not None and not np.array_equal(pf.foe, frame.foe):
            if f_edit is None:
                f_edit = frame.foe.copy()
            diff_f = pf.foe != frame.foe
            f_edit[diff_f] = pf.foe[diff_f]

    if Table.CARDS in v1_edits and frame.tables[Table.SEATS] is not None and len(frame.tables[Table.SEATS]) > 0:
        orig_c = frame.tables[Table.CARDS]
        new_c = v1_edits[int(Table.CARDS)]
        s_e = frame.tables[Table.SEATS].copy()
        for z_val, scol in (
            (int(Zone.DECK), SeatCol.DECK_COUNT),
            (int(Zone.HAND), SeatCol.HAND_COUNT),
            (int(Zone.DRAW), SeatCol.DRAW_COUNT),
            (int(Zone.DISCARD), SeatCol.DISCARD_COUNT),
        ):
            dropped = sum(
                max(1, int(orig_c[ci, CardCol.COUNT]))
                for ci in range(len(orig_c))
                if int(orig_c[ci, CardCol.ZONE]) == z_val and int(new_c[ci, CardCol.ZONE]) == int(Zone.NONE)
            )
            if dropped > 0:
                s_e[0, scol] = max(0, int(s_e[0, scol]) - dropped)
        v1_edits[int(Table.SEATS)] = s_e

    return patch_frame_inplace(
        frame,
        gvals_patch=g_patch or None,
        v1_edits=v1_edits or None,
        turn_edit=t_edit,
        foe_edit=f_edit,
    )


def explain_decision(
    *,
    loaded_model: Any,
    frame: Frame,
    history_vec: np.ndarray | None = None,
    active_bans: Sequence[int] = (),
    ux_extra_bans: Sequence[int] = (),
    ux_event: str | None = None,
    top_row: int = -1,
    alt_row: int = -1,
    candidate_rows: Sequence[int] | None = None,
    max_factors: int = DEFAULT_MAX_FACTORS,
    bf16_autocast: bool = False,
) -> dict[str, Any]:
    """Evaluate full-network entity counterfactuals & post-choice Critic heads in a single batched forward pass."""
    t0 = time.perf_counter_ns()
    n_act = frame.n_actions
    max_factors = max(1, min(int(max_factors), 5))

    if ux_event == "poison_lethal":
        return {
            "engine": "weight_attribution_v1",
            "top_row": int(top_row) if 0 <= top_row < n_act else 0,
            "alt_row": int(alt_row) if 0 <= alt_row < n_act else -1,
            "gap_logit": 0.0,
            "ux_rule": "poison_lethal",
            "val_dist": None,
            "outcome": None,
            "signals": [],
            "factors": [],
            "candidates": [],
            "n_probes": 0,
            "explain_ms": _finite(round((time.perf_counter_ns() - t0) / 1e6, 2), 0.0),
        }

    if n_act <= 1:
        return {
            "engine": "weight_attribution_v1",
            "top_row": 0 if n_act == 1 else -1,
            "alt_row": -1,
            "gap_logit": 0.0,
            "ux_rule": ux_event,
            "val_dist": None,
            "outcome": None,
            "signals": [],
            "factors": [],
            "candidates": [],
            "n_probes": 0,
            "explain_ms": _finite(round((time.perf_counter_ns() - t0) / 1e6, 2), 0.0),
        }

    tok = loaded_model.tok
    net_outer = loaded_model.net
    net = getattr(net_outer, "_orig_mod", net_outer)
    dev = loaded_model.device
    vocab = loaded_model.vocab
    catalog = getattr(loaded_model, "catalog", None)
    floors_scale = float(getattr(loaded_model, "floors_scale", 50.0))
    banned = set(int(x) for x in active_bans) | set(int(x) for x in ux_extra_bans)

    # 1. Build full-network entity ablation frames + bare-context base frame + deterministic post-choice frames
    all_probes = _build_full_network_entity_probes(frame, vocab, catalog)

    keep_hint: set[int] = set()
    if 0 <= top_row < n_act:
        keep_hint.add(int(top_row))
    if 0 <= alt_row < n_act:
        keep_hint.add(int(alt_row))
    if candidate_rows:
        for rr in candidate_rows:
            if 0 <= int(rr) < n_act:
                keep_hint.add(int(rr))
    # Strip 100% of external entities (uncapped) so bare-context base_gap_logit is always exact even in huge Act-3 decks
    base_frame = _build_stripped_base_frame(frame, vocab, all_probes, keep_hint)
    has_base = base_frame is not None

    probe_cap = MAX_ENTITY_PROBES_GPU if dev.type in ("cuda", "mps") else MAX_ENTITY_PROBES_CPU
    if len(all_probes) > probe_cap:
        all_probes.sort(key=lambda item: -int(item["priority"]))
        probes = all_probes[:probe_cap]
    else:
        probes = all_probes
    n_probes = len(probes)

    post_rows: list[int] = []
    post_frames: list[Frame] = []
    # Synthesize post-choice macro frames for all legal non-banned actions (<= 12 on macro screens)
    if not bool(frame.gvals[G.IN_COMBAT]) and n_act <= 16:
        for a_row in range(n_act):
            if a_row in banned:
                continue
            pf = _synthesize_post_macro_frame(frame, vocab, a_row)
            if pf is not None:
                post_rows.append(a_row)
                post_frames.append(pf)
        if len(post_frames) < 2:
            post_rows.clear()
            post_frames.clear()

    all_frames = [frame, *(pr["frame"] for pr in probes), *([base_frame] if base_frame is not None else []), *post_frames]
    B_all = len(all_frames)

    # 2. Encode all frames in one native C++ tokenizer call & run ONE SpireNet forward pass
    enc_all = tok.encode_batch(all_frames, sort=False)
    if history_vec is not None:
        enc_all.history[: 1 + n_probes + (1 if has_base else 0)] = history_vec
    b_cpu = tok.collate_encoded(enc_all, 0, B_all)
    types_cpu = b_cpu["types"].numpy()
    has_ms = bool((b_cpu["cond"][:, 1] > 1).any())
    has_crys = bool((types_cpu == int(Ent.CELL)).any())
    has_map = bool((types_cpu == int(Ent.MAP_NODE)).any())
    has_nc = (
        not bool(frame.gvals[G.IN_COMBAT])
        or int(frame.gvals[G.KIND]) != int(Kind.COMBAT)
        or len(post_frames) > 0
    )
    ff = BatchFastFlags(has_ms, has_crys, has_map, has_nc)
    b_dev = batch_to(b_cpu, dev, non_blocking=False)

    # Capture live-frame (sample 0) Self-Attention weights across all Transformer blocks at ~0 overhead
    attn_mean_mats: list[torch.Tensor] = []
    attn_peak_mats: list[torch.Tensor] = []
    handles: list[Any] = []
    tok_mask_0 = b_dev["tok_mask"][:1]
    for blk in net.blocks:
        def _make_qkv_hook(n_heads: int):
            def _qkv_hk(mod: Any, args: tuple[Any, ...], out: torch.Tensor) -> None:
                out0 = out[:1]
                _, T_, three_d = out0.shape
                d_h = (three_d // 3) // n_heads
                q, k, _ = out0.detach().float().view(1, T_, 3, n_heads, d_h).permute(2, 0, 3, 1, 4)
                scores = torch.matmul(q, k.transpose(-2, -1)) * (d_h ** -0.5)
                scores = scores.masked_fill(~tok_mask_0[:, None, None, :], float("-inf"))
                probs_h = torch.softmax(scores, dim=-1)[0]
                attn_mean_mats.append(probs_h.mean(dim=0))
                attn_peak_mats.append(probs_h.amax(dim=0))

            return _qkv_hk

        handles.append(blk.qkv.register_forward_hook(_make_qkv_hook(blk.h)))

    A_pad = int(b_cpu["act_mask"].shape[1])
    loaded_model.raw_score_box[0] = None
    try:
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16_autocast):
            out, _, _ = net._forward(b_dev, flags=ff)
            raw_box = loaded_model.raw_score_box[0]
            z_all_t = (
                raw_box.view(B_all, A_pad)[:, :n_act].float()
                if raw_box is not None
                else out["logits"][:, :n_act].float()
            )
            z_all = z_all_t.detach().cpu().numpy()
            masked_0 = out["logits"][0, :n_act].detach().float().cpu().numpy()
    finally:
        loaded_model.raw_score_box[0] = None
        for h in handles:
            h.remove()

    raw_0 = z_all[0]
    legal_rows = [
        r_i
        for r_i in range(n_act)
        if r_i not in banned and math.isfinite(float(masked_0[r_i])) and math.isfinite(float(raw_0[r_i]))
    ]
    legal_rows.sort(key=lambda r_i: (-float(raw_0[r_i]), r_i))
    if len(legal_rows) < 2:
        return {
            "engine": "weight_attribution_v1",
            "top_row": legal_rows[0] if legal_rows else 0,
            "alt_row": -1,
            "gap_logit": 0.0,
            "ux_rule": ux_event,
            "val_dist": None,
            "outcome": None,
            "signals": [],
            "factors": [],
            "candidates": [],
            "n_probes": B_all,
            "explain_ms": _finite(round((time.perf_counter_ns() - t0) / 1e6, 2), 0.0),
        }

    z_max = max(float(raw_0[r_i]) for r_i in legal_rows)
    exps = {r_i: math.exp(float(raw_0[r_i]) - z_max) for r_i in legal_rows}
    exp_sum = sum(exps.values()) or 1.0
    probs_by_row = {r_i: exps[r_i] / exp_sum for r_i in legal_rows}

    comp_rows, eff_alt = _select_competitive_rows(
        legal_rows, probs_by_row, frame, top_row, alt_row, candidate_rows
    )
    if not comp_rows or eff_alt < 0:
        return {
            "engine": "weight_attribution_v1",
            "top_row": comp_rows[0] if comp_rows else legal_rows[0],
            "alt_row": -1,
            "gap_logit": 0.0,
            "ux_rule": ux_event,
            "val_dist": None,
            "outcome": None,
            "signals": [],
            "factors": [],
            "candidates": [],
            "n_probes": B_all,
            "explain_ms": _finite(round((time.perf_counter_ns() - t0) / 1e6, 2), 0.0),
        }

    eff_top = comp_rows[0]

    # 3. Extract Critic & 51-bin HL-Gauss readout for live frame (index 0) and post-choice frames
    p_pwin = out["pwin_logit"].detach().float().cpu().numpy()
    p_fl = out["floors_pred"].detach().float().cpu().numpy() * floors_scale
    p_val = out["value"].detach().float().cpu().numpy()
    p_vlogits = out.get("value_logits")
    val_centers = getattr(net, "val_centers", None)

    cur_vdist = _compute_val_dist_stats(
        p_vlogits[0] if p_vlogits is not None else None,
        val_centers,
        float(p_val[0]),
    )
    in_combat = bool(frame.gvals[G.IN_COMBAT])
    cur_vdist["pwin"] = _finite(round(_sigmoid(float(p_pwin[0])), 5), 0.5)
    cur_vdist["floors"] = _finite(round(float(p_fl[0]), 3), 0.0)
    if in_combat:
        cur_vdist["hp_pred"] = _finite(round(float(out["hp_pred"][0].detach().float().cpu()), 4), 0.0)

    post_stats_by_row: dict[int, dict[str, float]] = {}
    base_idx = (1 + n_probes) if has_base else (0 if len(all_probes) == 0 else -1)
    post_base = 1 + n_probes + (1 if has_base else 0)
    for idx_p, r_i in enumerate(post_rows):
        bi = post_base + idx_p
        vd = _compute_val_dist_stats(
            p_vlogits[bi] if p_vlogits is not None else None,
            val_centers,
            float(p_val[bi]),
        )
        vd["pwin"] = _sigmoid(float(p_pwin[bi]))
        vd["floors"] = float(p_fl[bi])
        post_stats_by_row[r_i] = vd

    # 4. Map live-frame (sample 0) entity rows & action rows to padded token rows for peak-attention lookup
    R0, R1 = int(enc_all.row0[0]), int(enc_all.row0[1])
    dest_0 = b_cpu["dest"].numpy()[R0:R1]
    rel_0 = b_cpu["rel"].numpy()[R0:R1]
    types_0 = types_cpu[R0:R1]
    T_pad = int(b_cpu["tok_mask"].shape[1])
    Nk = int(b_cpu["kid_mask"].shape[0])
    Nv = int(b_cpu["var_mask"].shape[0])
    a0 = B_all * T_pad + Nk + Nv

    table_row_to_drow: dict[tuple[int, int], int] = {}
    for ent_t, tbl_id in (
        (Ent.CARD, Table.CARDS),
        (Ent.RELIC, Table.RELICS),
        (Ent.POTION, Table.POTIONS),
        (Ent.ORB, Table.ORBS),
        (Ent.CREATURE, Table.CREATURES),
    ):
        ent_us = [u for u, t in enumerate(types_0.tolist()) if t == int(ent_t)]
        for row_i, u_i in enumerate(ent_us):
            dr = int(dest_0[u_i])
            if 0 <= dr < T_pad:
                table_row_to_drow[(int(tbl_id), row_i)] = dr

    action_src_drow: dict[int, int] = {}
    action_tgt_drow: dict[int, int] = {}
    for u in range(len(dest_0)):
        d_i = int(dest_0[u])
        if a0 <= d_i < a0 + n_act:
            act_idx = d_i - a0
            src_dr = int(rel_0[u, 0])
            tgt_dr = int(rel_0[u, 1])
            if 0 <= src_dr < T_pad:
                action_src_drow[act_idx] = src_dr
            if 0 <= tgt_dr < T_pad:
                action_tgt_drow[act_idx] = tgt_dr

    attn_mean = torch.stack(attn_mean_mats, dim=0).mean(dim=0).cpu().numpy() if attn_mean_mats else None
    attn_peak = torch.stack(attn_peak_mats, dim=0).amax(dim=0).cpu().numpy() if attn_peak_mats else None

    sig_prob: dict[tuple[int, ...], float] = {}
    for r_i, p_i in probs_by_row.items():
        sg = _action_semantic_sig(frame, r_i)
        sig_prob[sg] = sig_prob.get(sg, 0.0) + p_i

    # 5. Assemble telemetry record for each competitive candidate row
    base_zero: float | None = None
    if base_idx >= 0:
        if not in_combat:
            for lr in legal_rows:
                _, lr_is_skip = _inspect_choice_card(frame, vocab, lr)
                if lr_is_skip and math.isfinite(float(z_all[base_idx, lr])):
                    base_zero = float(z_all[base_idx, lr])
                    break
        if base_zero is None:
            finite_base = [float(z_all[base_idx, lr]) for lr in legal_rows if math.isfinite(float(z_all[base_idx, lr]))]
            if finite_base:
                base_zero = float(np.median(finite_base))

    candidates_payload: list[dict[str, Any]] = []
    for rank_idx, c_row in enumerate(comp_rows):
        is_primary = rank_idx == 0
        rival = eff_alt if is_primary else eff_top
        c_prob = sig_prob.get(_action_semantic_sig(frame, c_row), probs_by_row.get(c_row, 0.0))
        r_prob = sig_prob.get(_action_semantic_sig(frame, rival), probs_by_row.get(rival, 0.0))
        gap_l = float(raw_0[c_row] - raw_0[rival])
        has_valid_base = (
            base_idx >= 0
            and base_zero is not None
            and math.isfinite(float(z_all[base_idx, c_row]))
            and math.isfinite(float(z_all[base_idx, rival]))
        )
        base_pick_l = float(z_all[base_idx, c_row] - base_zero) if has_valid_base else None
        base_rival_l = float(z_all[base_idx, rival] - base_zero) if has_valid_base else None
        base_gap_l = float(z_all[base_idx, c_row] - z_all[base_idx, rival]) if has_valid_base else None
        _, c_is_skip = _inspect_choice_card(frame, vocab, c_row)

        ents, top_probes = _rank_entity_factors(
            frame=frame,
            vocab=vocab,
            catalog=catalog,
            probes=probes,
            z_all=z_all,
            legal_rows=legal_rows,
            table_row_to_drow=table_row_to_drow,
            attn_mean=attn_mean,
            attn_peak=attn_peak,
            r=c_row,
            ref=rival,
            is_primary=is_primary,
            src_drow_r=action_src_drow.get(c_row, -1),
            tgt_drow_r=action_tgt_drow.get(c_row, -1),
            max_factors=max_factors,
        )

        cand_outcome: dict[str, Any] | None = None
        if c_row in post_stats_by_row and rival in post_stats_by_row:
            ps_c = post_stats_by_row[c_row]
            ps_r = post_stats_by_row[rival]
            d_pw = ps_c["pwin"] - ps_r["pwin"]
            d_val = ps_c["mean"] - ps_r["mean"]
            d_low = ps_c["cvar_low"] - ps_r["cvar_low"]
            d_high = ps_c["cvar_high"] - ps_r["cvar_high"]
            d_fl = ps_c["floors"] - ps_r["floors"]
            if d_low >= 0.010 and d_low > d_high + 0.006:
                risk_prof = "floor_safe"
            elif d_high >= 0.010 and d_high > d_low + 0.006:
                risk_prof = "high_ceiling"
            else:
                risk_prof = "balanced"
            cand_outcome = {
                "pwin_top": _finite(round(ps_c["pwin"], 5), 0.5),
                "pwin_alt": _finite(round(ps_r["pwin"], 5), 0.5),
                "d_pwin": _finite(round(d_pw, 5), 0.0),
                "d_val": _finite(round(d_val, 4), 0.0),
                "d_cvar_low": _finite(round(d_low, 4), 0.0),
                "d_cvar_high": _finite(round(d_high, 4), 0.0),
                "d_floors": _finite(round(d_fl, 3), 0.0),
                "risk_profile": risk_prof,
            }

        candidates_payload.append(
            {
                "row": int(c_row),
                "rival_row": int(rival),
                "rank": int(rank_idx + 1),
                "is_skip": bool(c_is_skip),
                "prob": _finite(round(c_prob, 4), 0.0),
                "rival_prob": _finite(round(r_prob, 4), 0.0),
                "gap_logit": _finite(round(gap_l, 4), 0.0),
                "base_gap_logit": _finite(round(base_gap_l, 4), 0.0) if base_gap_l is not None else None,
                "base_pick_logit": _finite(round(base_pick_l, 4), 0.0) if base_pick_l is not None else None,
                "base_rival_logit": _finite(round(base_rival_l, 4), 0.0) if base_rival_l is not None else None,
                "intrinsic_share": 0.5,
                "outcome": cand_outcome,
                "signals": [],
                "factors": ents,
                "top_probes": top_probes,
            }
        )

    lead = candidates_payload[0]
    top_cid, top_is_skip = _inspect_choice_card(frame, vocab, eff_top)

    return {
        "engine": "weight_attribution_v1",
        "top_row": int(eff_top),
        "alt_row": int(eff_alt),
        "top_is_card": bool(top_cid > 0),
        "top_is_skip": bool(top_is_skip),
        "prob_top": lead["prob"],
        "prob_alt": _finite(round(sig_prob.get(_action_semantic_sig(frame, eff_alt), probs_by_row.get(eff_alt, 0.0)), 4), 0.0),
        "gap_logit": _finite(round(float(raw_0[eff_top] - raw_0[eff_alt]), 4), 0.0),
        "intrinsic_share": 0.5,
        "ux_rule": ux_event,
        "val_dist": {
            "mean": _finite(round(cur_vdist["mean"], 4)),
            "std": _finite(round(cur_vdist["std"], 4)),
            "cvar_low": _finite(round(cur_vdist["cvar_low"], 4)),
            "cvar_high": _finite(round(cur_vdist["cvar_high"], 4)),
            "pwin": cur_vdist["pwin"],
            "floors": cur_vdist["floors"],
            **({"hp_pred": cur_vdist["hp_pred"]} if "hp_pred" in cur_vdist else {}),
        },
        "outcome": lead["outcome"],
        "signals": [],
        "factors": lead["factors"],
        "candidates": candidates_payload,
        "n_probes": B_all,
        "explain_ms": _finite(round((time.perf_counter_ns() - t0) / 1e6, 2), 0.0),
    }
