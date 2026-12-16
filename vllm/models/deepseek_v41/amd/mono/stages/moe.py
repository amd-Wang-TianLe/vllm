# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py; the down stage by queue units
# (`run_down_y`) from 0d1da623 kernels/moe.py
"""The mono layer's MoE stages: one V4.1 layer's FFN, from the FFN seam's normed
rows to the reduced output (its TP all-reduce in-kernel).

One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
E routed experts and top-k (`MoeBuild`: the target's 384 / 6, the DSpark
draft's 128 / 3). The rank holds every routed expert's 1/TP of the
intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
Stages, with TP4's task counts:

    xq      (S): the row as MXFP8 for the routed experts (aiter
            ``fused_mx_quant_moe_sort``: amax seeded 1e-10) and for the shared
            one (ATOM ``quantize_fp8``: amax floored 1e-4) -> X8R, X8 (plain
            words, then the token's flag X8RDY)
    router  (E / 16 x 4, 16 rows x a quarter of K): bf16 GEMV -> the part's
            f32 sum -> LOGIT
    route   (S): the parts summed in order -> bf16 logits; aiter
            ``topk_gating_kernel_opt`` (sqrtsoftplus + bias, top-k, renormalized
            x 1.5), one wave a token -> ROUTE
    shared  (36, 16 gate + 16 up rows): FP8 GEMV -> bf16 -> aiter silu_and_mul
            (gate <= 10, up in [-10, 10], ocml exp) -> bf16 -> SMID
    ug      (|U| x 9, 2 x (32 gate + 32 up) rows of one expert of the union U of
            every token's top-k -- the draft's |U| x 18 of 1 x (32 + 32):
            ``RouteShape.ug_groups``; w13 gate / up interleaved a 16-row tile):
            the MXFP4 x MXFP8 GEMV, a wave the gate and up 16-row tiles of one
            32-row scale block over a half (the draft's: a quarter) of K (each
            B operand from LDS read once for both), the slices summed
            pairwise; then its epilogue:
            clamp, silu x up, bf16,
            and the stage-2 input quant to MXFP8 (amax seeded 1e-10, the ceil
            code) -> MID (plain words at device scope, then the task's flag, UGF)
    down    (320, 16 rows; a CTA's two run together): per expert of U the MXFP4
            x MXFP8 GEMV of its intermediate (x its routing weight -> bf16),
            summed in each token's top-k order, rounded to bf16 at every add
            (aiter's stage 2 adds bf16 atomically, in no fixed order); the
            shared expert's FP8 down projection (quantize_fp8 of SMID) -> bf16;
            routed + shared -> bf16 -> pushed to every rank's FFN region
    reduce  (160, 32 columns): the TP partials in rank order 0 .. TP - 1
            (``sum_partials``), fp32 -> bf16 -> ``out``
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (
    FOLD_MANT,
    FOLD_T0,
    FOLD_T1,
    acc_scaled,
    bf16_hi_pair,
    byte_exp2,
    fold_tables,
    fp4x8_fnuz,
    fp4x8_lut,
    mfma_fp8,
    pair_i64,
    pin_acc,
)
from vllm.models.deepseek_v41.amd.mono.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    UNIT_SCALE,
    clamp_fp8,
    code_ceil,
    fp4_tile_load,
    mfma_scaled,
    oob,
    oob_rsrc,
    rcp_pow2,
    scale_index,
    udiv,
    umod,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    _hw_f32,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    fresh,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lane_gather,
    lanes_below,
    popcount,
    row_sum,
    rsrc,
    sum_partials,
    traced,
    uniform,
    xshfl,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import stamp as stamp_lds
from vllm.models.deepseek_v41.amd.mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from vllm.models.deepseek_v41.amd.mono.common.sync import preg, publish, sreg
from vllm.models.deepseek_v41.amd.mono.stages import moe_plan as mplan
from vllm.models.deepseek_v41.amd.mono.stages.dims import UG_PART

# helpers the kernel calls are imported by name: FlyDSL keys a build by the
# source of the same-directory functions it names, never through a module
from vllm.models.deepseek_v41.amd.mono.stages.gemv import (
    MFMA_N,
    ROWS,
    TILE,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    ld_f32,
    ld_vec,
    lds_at,
    lds_row,
    lds_tail,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import (
    MASK_WORDS,
    UG_ITEMS,
    UG_QUARTERS,
    UG_SK_ROUNDS,
    UG_SK_SLICES,
    MoeBuild,
    route_shape,
)
from vllm.models.deepseek_v41.amd.mono.stages.router import PARTS as ROUTER_PARTS
from vllm.models.deepseek_v41.amd.mono.stages.router import (
    _k0s,
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from vllm.models.deepseek_v41.amd.mono.stages.seam import COLS as SLICE_COLS
from vllm.models.deepseek_v41.amd.mono.stages.seam import (
    EPS,
    HIDDEN,
    SLICES,
    SQ_TASKS,
    attn_peer_bytes,
)
from vllm.models.deepseek_v41.amd.mono.stages.seam import fma as fma_f32
from vllm.models.deepseek_v41.amd.mono.weights942 import FOLD_HALVES, FOLD_NONE

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS  # 320
# (task, slot) scale blocks a down wave holds a round (``stage_down``): 3 took
# no less time, 4 spills
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
DOWN_PIPE_PICKS = 72
# tuned, past DOWN_PIPE_PICKS: a CTA of this many down tasks pipelines its rounds
# through LDS (``down_rounds_pipe``)
DOWN_PIPE_N = (2,)
# tuned: the shared down rows of the two-task CTAs' tiles are computed by the
# next one-task CTAs to arrive and handed over through SDX (``dsh_offload``)
DSH_UNITS = 2 * (DOWN_TASKS - BLOCKS)
# the CTAs it needs: arrival ranks 0 .. DSH_RANKS - 1 (two-task CTAs, then the
# units' CTAs and the helpers they wait on)
DSH_RANKS = 3 * (DOWN_TASKS - BLOCKS)
# a reduce task's columns: at 128 a thread polled 6 pairs at 48 rows, each
# pass a round trip in series (32: 1-2 passes, S=48 -1 us)
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS  # 160
# the first thread of the waves that poll and sum the TP ranks' pairs at one
# token tile (`down_tail_942`): waves that issue no remote store, whose acks
# a poll's wait would take too (vmcnt counts in issue order)
TAIL_R0 = 4 * 64
# the first thread of the tail's pushes (`tail_push_942`): waves 1 .., so a
# poller wave of SIMD 0 (wave 4; a two-task CTA's wave 0 too) shares its
# SIMD with no push
TAIL_PUSH0 = 64
# the s_sleep between a tail poller's passes (`ffn_poll_942`)
TAIL_SLEEP = 0
# CTA b polls route copy b % ROUTE_COPIES: every CTA on one small region
# serializes on its lines (S=24: -0.5 us)
ROUTE_COPIES = 8
X8_WORDS = HIDDEN // 4
TAGS = 256  # the ug queue's / down count's slots, a word each: ``c["tag"]`` picks one

XQ0 = 0
DOWN0 = 0
RED0 = 0


# ``timeline`` stamps: kernel start, then the end of each stage's task loop
TL_STAGES = ("xq", "router", "route", "shared", "ug", "down", "reduce")
TL_POINTS = 1 + len(TL_STAGES)
# More stamps inside the ug stage of a step with one token tile, after the
# stage points: when this CTA has the X8R rows and the route table in LDS,
# when wave 0 of the CTA has finished the GEMV of its last ug task, and when
# all 8 waves have (the barrier before the epilogue). The last two are the
# shader clock counter at the first two points, for the clock rate in
# between. Only K2 and the FFN launch store them (their ``c["tl_mark"]``).
TL_UG_POINTS = (
    "ug inputs",
    "ug gemv",
    "ug gemv all",
    "ug inputs clock",
    "ug gemv clock",
)


# the MoE stages' kernel arguments, in launch order
ARGS = (
    "x",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    tokens, experts, topk = key.tokens, key.experts, key.topk
    rs = route_shape(key)
    d = rs.dims
    pairs = {
        # the routed experts' MXFP8 x (aiter's fused_mx_quant_moe_sort) and the
        # shared expert's (ATOM quantize_fp8): their amax floors differ
        "x8r": tokens * X8_WORDS // 2,
        "x8rs": tokens * HIDDEN // 32 // 2,
        "x8": tokens * X8_WORDS // 2,
        "x8s": tokens * HIDDEN // 32 // 2,
        # a token's four MXFP8 regions written (plain words): ``stage_xq``
        "x8rdy": tokens,
        "logit": tokens * experts * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * topk,
        "smid": tokens * d.sh_inter,
        # SMID quantize_fp8'd (``smid_quant``): the down stage's MXFP8 rows
        "smq": tokens * d.sh_inter // 4,
        "smc": tokens * d.sh_inter // 32,
        # a pick a row, in the slot order (``RouteShape.order0``)
        "mid": rs.picks * d.mid_words,
        "mids": rs.picks * d.inter // 32,
        # an ug task's done flag (``stage_ug``), or a spread ug column's
        # (``stage_ug_spread``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ugf_parts,
    }
    if rs.spread:
        # the spread ug's split rounds: a wave's partial C each, its live
        # lanes' values as mailbox pairs (``ug_item_put``)
        pairs["ugp"] = rs.sk_units * UGP_PAIRS
    # the ug task queue: a word a mailbox tag (a layer), counting up from the
    # step's clear (``take_ug_task``); plain words, 2 a pair
    pairs["ugq"] = TAGS // 2
    # the down stage's arrival count, a word a tag (``take_down_rank``)
    pairs["dq"] = TAGS // 2
    if rs.spread:
        # the extra down tiles' (tile, slot) units run by every CTA
        # (``down_rounds_942``): their routed contributions, [extra tile][pick]
        # [8 words] bf16 pairs, a mailbox pair each (the combiner polls the
        # words themselves: ``xdc_gather_store``)
        pairs["xdc"] = down_plan_942(rs)[1] * rs.picks * 8
    if rs.down_y:
        # down by queue units: the unit queue, DY [pick][HIDDEN] and SDO
        # [task][token][16] (tagged pairs)
        pairs["dnq"] = TAGS // 2
        pairs["dy"] = rs.picks * HIDDEN // 2
        pairs["sdo"] = DOWN_TASKS * tokens * ROWS // 2
    if key.tuned:
        # an offloaded shared down unit's rows, [unit][token][16 rows], and
        # each two-task CTA's own tile by its rank (``dsh_offload``)
        pairs["sdx"] = DSH_UNITS * tokens * ROWS
        pairs["dpb"] = DOWN_TASKS - BLOCKS
    return pair_layout(pairs.items())


def peer_bytes(tokens: int, tp: int) -> int:
    """FFN: `[source rank][token][hidden / 2]` bf16 pairs (`region_pair`; the
    fast build: the same pairs as `[source rank][down task][token][8]`,
    `task_pair`)."""
    return tp * tokens * HIDDEN // 2 * 8


def ffn_offset(tokens: int, tp: int) -> int:
    """FFN's byte offset in the peer buffer: past the ATTN region."""
    return attn_peer_bytes(tokens, tp)


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def task_pair(src, task, t, s, rp):
    """gfx942 at TP8: the FFN region as `[source rank][down task][token][8 pairs]`, a
    down task's pushes to a rank one contiguous run (`region_pair`: a token
    row's 8 pairs a run)."""
    return ((src * DOWN_TASKS + task) * s + t) * (ROWS // 2) + rp


# ---------------------------------------------------------------- xq
@traced
def stage_xq(c, t):
    """Token t, a group of 32 a thread."""
    tid = c["tid"]
    a = c["args"]
    # thread g < 160 owns the 32 values of group g; the rest mirror thread 159
    g = fx.min(tid, HIDDEN // 32 - 1)
    mine = tid < HIDDEN // 32
    # 32 bf16 as four 16-byte loads (a load an element made the stage issue bound)
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                (t * HIDDEN + g * 32) // 2 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=c["x_cm"],
            )
        )
        for q in range(4)
    ]
    v = [(bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2]) for i in range(32)]
    amax0 = abs(v[0])
    for y in v[1:]:
        amax0 = fx.max(amax0, abs(y))
    # the routed experts' (aiter fused_mx_quant_moe_sort): amax floored 1e-10;
    # the shared expert's: vLLM's mxfp8_e4m3_quantize (its MXFP8 linear)
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))
        put_mxfp8_group_vllm(c, "x8", "x8s", t, g, v, amax0)


def put_mxfp8_group(c, words_mb, codes_mb, t, g, v, amax):
    """Token t's group g of 32 values `v` as MXFP8 (the ceil code of
    `amax` / 448, x / scale clamped, RNE) -> scratch `words_mb` /
    `codes_mb` (plain words: the token's X8RDY announces them)."""
    code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
    inv = rcp_pow2(code)
    words = []
    for w4 in range_constexpr(4):
        if const_expr(GFX942):
            # The routed experts' FP4 conversion on gfx942 gives the even K of
            # each 8-value chunk first, then the odd K (``fp4x8_fnuz``), so
            # their activations are stored in that order too.
            ws = [
                fp8_pack4(*[clamp_fp8(v[8 * w4 + 2 * i + h] * inv) for i in range(4)])
                for h in range(2)
            ]
        else:
            ws = [
                fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
                for h in range(2)
            ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(fx.Int32(code), c[codes_mb], t * (HIDDEN // 32) + g)


FLT_MIN = 1.1754943508222875e-38


def vllm_mx_code(amax):
    """VLLM's `mxfp8_e4m3_quantize` scale code of a 32-group: the smallest
    power of two >= RN(max(amax, FLT_MIN) / 448), clamped to [0, 254]."""
    a = fx.max(amax, fx.Float32(FLT_MIN))
    q = div_rn(a, fx.Float32(FP8_MAX), fx.Float32(1.0 / FP8_MAX))
    bits = q.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    sub = (bits > 0x400000).select(fx.Int32(1), fx.Int32(0))
    e = (bits < 0x800000).select(sub, e)
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))


def put_mxfp8_group_vllm(c, words_mb, codes_mb, t, g, v, amax):
    """`put_mxfp8_group` with vLLM's rule (`vllm_mx_code`; x * 2^(127 - code),
    which code 0 keeps finite)."""
    code = vllm_mx_code(amax)
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(fx.Int32(code), c[codes_mb], t * (HIDDEN // 32) + g)


# ---------------------------------------------------------------- router
def router_task_weights(c, task):
    """`stage_router`'s weight operands of task `task`: loads only, issued
    before the x wait (the gate weight needs nothing of this step)."""
    experts = c["rs"].experts
    per_group = experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    return router_weight_loads(
        c["args"]["gate_w"], tile, part, c["lane"], c["wave"], CM_NT
    )


@traced
def stage_router(c, task, wvs=None):
    """Router task (token group, row tile, K part): K part `part` of rows
    16 `tile` .. of the bf16 gate weight [experts, 5120] times the group's
    tokens (`RouteShape.router_groups`), a token tile at a time -- the
    decode router's tile (`router`), the
    same tiles in the same order -> the part's f32 sum (`route` sums the
    parts in order, rounds to bf16). Every tile's x loads issue first: a task
    over every token's tiles in series read their x serially (48 rows: a router
    CTA 9 us, 8 of them x)."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    experts = c["rs"].experts
    groups, per = c["rs"].router_groups
    per_group = experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    g0 = 0 if groups == 1 else task // per_group * per
    # the group's token tiles: (first token, tokens), tokens traced past one group
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    if const_expr(wvs is None):
        wvs = router_weight_loads(a["gate_w"], tile, part, lane, wave, CM_NT)
    xs = [router_x_loads(a["x"], part, n, lane, wave, c["x_cm"], t0) for t0, n in tiles]
    for (t0, n), xvs in zip(tiles, xs):
        router_tile_mfma(wvs, xvs, lane, wave, red)
        gpu.barrier()
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            v = row_sum(red, r, tl)
            c["put"](
                c["logit"],
                (plus(t0, tl) * experts + tile * ROWS + r) * ROUTER_PARTS + part,
                v,
            )
        gpu.barrier()


# K2's tuned seam at one token tile with the attention's RS / AG
# (``layer.run_ffn``'s ``sq``): the router tasks on CTAs no seam task holds,
# which make their x from LIN and the norm's square partials themselves
def router_sq_ctas(s, ctas, owners):
    """`router_sq_task`'s CTAs: the seam's gate CTAs (SLICES ..; the sq
    seam runs its gates on the attention all-reduce's owners, `layer.run_ffn`),
    those past its norms (SLICES + 2 s ..) to BLOCKS, then those past the
    `owners` (none of them: an owner's sums end late)."""
    return s + (BLOCKS - (SLICES + 2 * s)) + (ctas - (BLOCKS + owners))


def router_sq_task(bid, n, s, ctas, owners):
    """CTA `bid`'s router task (`n` of them) or past them, over
    `router_sq_ctas` in that order."""
    a1 = SLICES + 2 * s
    n1 = BLOCKS - a1
    a2 = BLOCKS + owners
    assert 0 < n <= router_sq_ctas(s, ctas, owners), (n, s, ctas, owners)
    r = bid - SLICES
    r = (bid >= a1).select(bid - a1 + s, r)
    r = (bid >= a2).select(bid - a2 + s + n1, r)
    ok = (
        (bid >= SLICES)
        & ((bid < SLICES + s) | (bid >= a1))
        & ((bid < BLOCKS) | (bid >= a2))
        & (r < n)
    )
    return ok.select(r, fx.Int32(1 << 20))


def router_sq_tasks(c):
    """The tasks of `run_moe`'s sq router: a tile of a K part each, a task at
    most a CTA (`router_sq_ctas`)."""
    s, rs = c["S"], c["rs"]
    assert rs.router_tasks == rs.experts // ROWS * ROUTER_PARTS
    assert rs.router_tasks <= router_sq_ctas(s, rs.ctas, c["rs_owners"])
    return rs.router_tasks


ROUTER_SQ_KSTEPS = HIDDEN // 32 // WAVES // ROUTER_PARTS  # a wave's K steps a tile


def router_sq_slots(s, lane, wave):
    """`stage_router_sq`'s normalize chunks of a thread (a token's 8
    columns each): wave w's lanes take the chunks of wave w's own MFMA
    operands (its K steps' 32 columns of every token, `router._k0s`), so a
    wave reads back from LDS only the rows it wrote, no barrier between.
    -> [(token, chunk of the part's columns, live)] (a slot past the wave's
    chunks repeats its last, not stored)."""
    per = s * ROUTER_SQ_KSTEPS * 4
    out = []
    for k in range(-(-per // 64)):
        m = lane + 64 * k
        live = m < per
        m = fx.min(m, per - 1)
        r = m % (ROUTER_SQ_KSTEPS * 4)
        out.append(
            (m // (ROUTER_SQ_KSTEPS * 4), (wave + WAVES * (r // 4)) * 4 + r % 4, live)
        )
    return out


def router_sq_early(c, bid):
    """K2's sq router CTA's gate weights (`router_task_weights` of its
    task, the same loads: the same operands), then its norm weights
    (`stage_router_sq`'s), flat; issued by `layer.run_ffn` ahead of its
    gate stage (a CTA past the router tasks: loads out of range, no traffic,
    zeros). The router's entry drains the vector memory counter (an LLVM
    vmcnt at the join past the gates), which on a back CTA waits on its
    attention RS stores (system scope): weights issued past it would land
    past the LIN their x poll waits on, and that poll, in order behind them,
    would see LIN late. Issued here the drain covers them too: they land
    before the poll issues. No branch around them (LLVM merged one into the
    router's own,
    the loads sunk past the drain)."""
    nq = router_sq_tasks(c)
    first = router_sq_task(bid, nq, c["S"], c["rs"].ctas, c["rs_owners"])
    live = first < nq
    q = fx.min(first, nq - 1)
    j, p = q // ROUTER_PARTS, q % ROUTER_PARTS
    per_group = c["rs"].experts // ROWS * ROUTER_PARTS
    lane, wave = c["lane"], c["wave"]
    r_w = oob_rsrc(c["args"]["gate_w"], live)
    words = []
    task = j * ROUTER_PARTS + p
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    row = tile * ROWS + lane % 16
    for k0 in _k0s(part, lane, wave):
        v = fx.Vector(
            bo.buffer_load(
                r_w,
                oob(live, (row * HIDDEN + k0) // 2),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        words += [v[e] for e in range(4)]
    assert len(words) == ROUTER_SQ_KSTEPS * 4
    # the norm weights of the part's columns, as ``stage_router_sq`` reads
    # them (its `slots`, `cols`)
    kp = HIDDEN // ROUTER_PARTS
    r_n = oob_rsrc(c["norm_w"], live)
    for _, cc, _ in router_sq_slots(c["S"], lane, wave):
        col = p * kp + 8 * cc
        v = fx.Vector(
            bo.buffer_load(r_n, oob(live, col // 2), vec_width=4, dtype=T.i32)
        )
        words += [v[e] for e in range(4)]
    return fx.Vector.from_elements(words, fx.Int32)


def router_sq_unflat(wf):
    """`router_sq_early`'s flat words -> `stage_router_sq`'s (`wvs`,
    `nwv`)."""
    wvs = [
        fx.Vector.from_elements([wf[k * 4 + e] for e in range(4)], fx.Int32)
        for k in range(ROUTER_SQ_KSTEPS)
    ]
    n0 = ROUTER_SQ_KSTEPS * 4
    nwv = [
        fx.Vector.from_elements([wf[n0 + 4 * i + e] for e in range(4)], fx.Int32)
        for i in range((len(wf) - n0) // 4)
    ]
    return wvs, nwv


ROUTER_SQ_ROW = HIDDEN // ROUTER_PARTS // 2 + 4  # a token's words in LDS (+4: banks)


def bf16_bits_rne(y):
    """Y rounded to bf16 (nearest even), its bits in the high half: LLVM's
    fptrunc for every value but a NaN with low half bits or a clear quiet
    bit, which it quiets. `stage_router_sq`'s products (bf16 x and weights,
    an rstd of their sums, IEEE-mode VALU) are never such a NaN: theirs are
    quiet with zero low halves."""
    b = y.bitcast(fx.Int32)
    return b + ((b >> 16) & 1) + fx.Int32(0x7FFF)


def bf16_word_perm(lo_bits, hi_bits):
    """Two `bf16_bits_rne` -> one word (lo first), as `bf16_pair` packs, in
    one v_perm_b32: the high halves' bytes (lo's 2, 3, then hi's 2, 3)."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.perm",
            [
                fx.Int32(hi_bits).ir_value(),
                fx.Int32(lo_bits).ir_value(),
                fx.Int32(0x07060302).ir_value(),
            ],
            [],
            [],
        )
    )


def row16_sum(x):
    """`butterfly(x, (1, 2, 4, 8))`, bit for bit, one fused DPP add a level:
    past levels 1 and 2 a quad's lanes hold one value, past 4 a half row's,
    so row_half_mirror (lane 7 - i of the half row) reads the xor-4 partner's
    value and row_mirror (lane 15 - i) the xor-8 partner's."""
    for ctrl in (0xB1, 0x4E, 0x141, 0x140):
        x = x + fx.Int32(
            update_dpp_i32(fx.Int32(0), x.bitcast(fx.Int32), ctrl, 0xF, 0xF, True)
        ).bitcast(fx.Float32)
    return x


@traced
def stage_router_sq(c, task, wvs, nwv):
    """`stage_router` of K2's `sq` seam (one token tile; `wvs`, `nwv`: the
    gate and norm weights, `router_sq_early`): the part's x made
    here from the layer input (LIN) and the norm's square partials (NSQ,
    `seam.stage_reduce_slice_sq`), one hop past the slices. Each wave sums a
    token's 64 partials in the norm's remaining butterfly levels -> its rstd
    (`seam.stage_norm`'s, bit for bit); every thread then normalizes 8
    columns of a token at a time as the norm does (bf16((x rstd) w)) into LDS
    (a token a row), where the waves read their MFMA operands: a wave the
    columns of its own operands (`router_sq_slots`), so no barrier between.
    The same operands as the norm's rows, so the same sums."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    experts = c["rs"].experts
    per_group = experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    kp = HIDDEN // ROUTER_PARTS
    xl, rr = c["x8l"], red + WAVES * 64 * 4
    nsq, lin, poll = c["nsq"], c["lin"], c["poll"]
    # the logits' region: K2's own lines (``rlogit``) when the launch has them
    lreg = c["rlogit"] if "rlogit" in c else c["logit"]
    # (``router_sq_slots``) a wave normalizes its own MFMA operands' chunks
    slots = router_sq_slots(s, lane, wave)
    chs = [live for _, _, live in slots]
    tcs = [t for t, _, _ in slots]
    ccs = [cc for _, cc, _ in slots]
    cols = [part * kp + 8 * cc for cc in ccs]
    assert len(nwv) == len(cols)
    # a cheap wait first, a pair a lane: the last token's of one of the
    # part's slices (each slice's LIN a step ahead of its square partials);
    # then the partials and the columns in one batch, mostly one round trip
    # (each spin of it reads the part's whole x: a spin a CTA's 33 KB)
    # off the sums' path, ahead of the waits: the norm weights as f32, and
    # the row sums' LDS and logit addresses (pinned: LLVM would sink them past
    # the MFMAs' barrier)
    nwf = [
        [
            fresh(f(fx.Int32(nwv[i][k])).bitcast(fx.Int32)).bitcast(fx.Float32)
            for k in range(4)
            for f in (bf_lo, bf_hi)
        ]
        for i in range(len(chs))
    ]
    r_ = tid % ROWS
    tl = tid // ROWS % s
    # (a thread past the tile's S rows: unused)
    ti = tid // (ROWS * s)
    rs_at = fresh(ti * (WAVES * 64 * 4) + (16 * (r_ // 4) + tl) * 4 + r_ % 4)
    lg_at = fresh((tl * experts + tile * ROWS + r_) * ROUTER_PARTS + part)
    # the normalize's LDS addresses in 16 B units (pinned, their alignment
    # in sight): its chunks' rows, its operands' first
    assert ROUTER_SQ_ROW % 4 == 0
    xa = [fresh(tcs[i] * (ROUTER_SQ_ROW // 4) + ccs[i]) for i in range(len(chs))]
    tok = fx.min(lane % 16, s - 1)
    xr = fresh(
        tok * (ROUTER_SQ_ROW // 4) + (_k0s(part, lane, wave)[0] - part * kp) // 8
    )
    pk = fx.min(lane, kp // SLICE_COLS - 1) * SLICE_COLS + SLICE_COLS - 4
    poll([(lin, ((s - 1) * HIDDEN + part * kp + pk) // 2, 1)])
    specs = [(nsq, fx.min(wave, s - 1) * SQ_TASKS + lane, 1)]
    for i in range_constexpr(len(chs)):
        at = (tcs[i] * HIDDEN + cols[i]) // 2
        specs += [(lin, at, 2), (lin, at + 2, 2)]
    got = poll(specs)
    # the norm's levels: a 16-lane row a wave's sum (butterfly), then
    # (W0 + W1) + (W2 + W3) of the rows' (lanes 0, 16, 32, 48)
    rows = row16_sum(got[0][0].bitcast(fx.Float32))
    wsum = [
        fx.Int32(
            rocdl.readlane(
                T.i32, rows.bitcast(fx.Int32).ir_value(), fx.Int32(16 * k).ir_value()
            )
        ).bitcast(fx.Float32)
        for k in range(4)
    ]
    tot = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3])
    rstd = hw_rsq(fma_f32(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))
    if (lane == 0) & (wave < s):
        fx.ptr_store(rstd, rr + wave)
    gpu.barrier()
    # every chunk's rstd read in flight before the first waits
    rv = [fx.ptr_load(rr + tcs[i]) for i in range(len(chs))]
    for i in range_constexpr(len(chs)):
        r = rv[i]
        words = got[1 + 2 * i] + got[2 + 2 * i]
        xs = []
        for k in range_constexpr(4):
            xs += [bf_lo(words[k]), bf_hi(words[k])]
        nw = nwf[i]
        # ``stage_norm``'s bf16((x rstd) w), packed as its rows
        ys = [bf16_bits_rne((xs[j] * r) * nw[j]) for j in range(8)]
        wd = [bf16_word_perm(ys[2 * h], ys[2 * h + 1]) for h in range(4)]
        if chs[i]:
            fx.ptr_store(fx.Vector.from_elements(wd, fx.Int32), xl + xa[i] * 4)
    # no barrier: a wave reads back only the chunks it wrote (its LDS ops in
    # order)
    rocdl.sched_barrier(0)
    # (`router._k0s`: a wave's K steps WAVES * 32 columns apart)
    xvs = [
        fx.Vector(
            fx.ptr_load(
                xl + (xr * 4 + i * (WAVES * 16)),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for i in range(ROUTER_SQ_KSTEPS)
    ]
    # every operand's read in flight before the first MFMA waits (the
    # scheduler would interleave them with the MFMAs: an LDS round trip a
    # pair of K steps)
    rocdl.sched_barrier(0)
    rocdl.s_waitcnt(lgkmcnt=0)
    router_tile_mfma(wvs, xvs, lane, wave, red)
    gpu.barrier()
    if tid < ROWS * s:
        # `row_sum`'s sum, at the addresses made ahead
        v = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            v = v + fx.ptr_load(red + (rs_at + w * 64 * 4))
        c["put"](lreg, lg_at, v)
    gpu.barrier()


# ---------------------------------------------------------------- route
def _score(x):
    """sqrt(log2(1 + exp2(x log2e)) ln2), x itself past 20 (topk_gating)."""
    sp = fx.Float32(
        (x > fx.Float32(20.0)).select(
            x,
            _hw_f32(
                "llvm.amdgcn.log.f32", fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))
            )
            * fx.Float32(LN2),
        )
    )
    return fx.Float32(fmath.sqrt(sp))


# The route's top-k compares order-preserving integer keys of its f32 values:
# the bits, the magnitude bits flipped when negative. No value is -0.0 or NaN
# (a score is >= +0, a NaN went to -inf), so the integer max is the f32 max and
# equal keys are equal values.
_KEY_NEG_INF = -2139095041  # -inf's key: 0xFF800000 ^ 0x7FFFFFFF


def _order_key(x):
    b = x.bitcast(fx.Int32)
    return b ^ (b < 0).select(fx.Int32(0x7FFFFFFF), fx.Int32(0))


# (DPP control, row mask): quad_perm [1,0,3,2], [2,3,0,1], row_half_mirror,
# row_mirror (each row's max in all its lanes), row_bcast:15 into rows 1 and 3,
# row_bcast:31 into rows 2 and 3 (the wave's max in lane 63)
_WAVE_MAX_DPP = (
    (0xB1, 0xF),
    (0x4E, 0xF),
    (0x141, 0xF),
    (0x140, 0xF),
    (0x142, 0xA),
    (0x143, 0xC),
)


def _wave_max_key(x):
    """The wave's largest key (uniform), read out of lane 63: VALU steps only
    (the xor butterfly's 32 / 16 steps are LDS round trips, a top-k round's
    latency on the route's path)."""
    # a lane the step does not write takes the max's identity (LLVM then folds
    # each move into its max: one v_max_i32_dpp a step)
    none = fx.Int32(-(2**31))
    for n, (ctrl, rows) in enumerate(_WAVE_MAX_DPP):
        if n == 0:
            # (quad_perm: every lane's source lane is valid) bound_ctrl, so LLVM
            # folds the move without a copy of x to keep the identity in
            x = fx.max(
                x, fx.Int32(update_dpp_i32(fx.Int32(0), x, ctrl, rows, 0xF, True))
            )
        else:
            x = fx.max(x, fx.Int32(update_dpp_i32(none, x, ctrl, rows, 0xF, False)))
    return fx.Int32(rocdl.readlane(T.i32, x.ir_value(), fx.Int32(63).ir_value()))


def _first_lane(bal):
    """The lowest lane of a ballot no lane leaves empty (s_ff1, no zero
    case)."""
    return fx.Int32(fx.Int64(llvm.intr_cttz(fx.Int64(bal).ir_value(), True)))


def route_topk(keys, idxs, orig, lane, topk, ept):
    """`stage_route`'s top-k rounds (`route_par`) over each lane's
    candidates sorted best first (order keys, expert ids, unbiased scores):
    -> pick (lane % topk)'s id and score, and the picks' score sum in pick
    order.

    A round's winner is the wave's largest head key, the lowest such lane on
    a tie (the first bit of the heads' ballot); the winner's candidates then
    shift up a register. A lane with none left shows SENT, a key below every
    key, as its head: it never ties the max, which some lane's candidate
    always holds (64 ept candidates, topk rounds). So each round's head is
    the cursor walk's candidate, its winner the walk's winner (the lane of
    expert e is e % 64, its readlane the walk's), without the cursor's select
    chain on every round's path; a position no later round reaches is not
    shifted."""
    sent = fx.Int32(_KEY_NEG_INF - 1)
    hk = [keys[i] if i < ept else sent for i in range(topk)]
    hi = [idxs[i] if i < ept else fx.Int32(0) for i in range(topk)]
    ho = [orig[i] if i < ept else fx.Float32(0.0) for i in range(topk)]
    mine = umod(lane, topk)
    total = fx.Float32(0.0)
    my_id, my_w = fx.Int32(0), fx.Float32(0.0)
    for k in range(topk):
        best = _wave_max_key(hk[0])
        win = _first_lane(ballot(hk[0] == best))
        win_id = fx.Int32(rocdl.readlane(T.i32, hi[0].ir_value(), win.ir_value()))
        w = fx.Int32(
            rocdl.readlane(T.i32, ho[0].bitcast(fx.Int32).ir_value(), win.ir_value())
        ).bitcast(fx.Float32)
        total = total + w
        mk = mine == k
        my_id = mk.select(win_id, my_id)
        my_w = mk.select(w, my_w)
        if k < topk - 1:
            won = lane == win
            for j in range(topk - 1 - k):
                hk[j] = won.select(hk[j + 1], hk[j])
                hi[j] = won.select(hi[j + 1], hi[j])
                ho[j] = won.select(ho[j + 1], ho[j])
    return my_id, my_w, total


@traced
def stage_route(c, t):
    """VLLM's topk_hash_softplus_sqrt for token t on wave 0 (f32 logits)."""
    lane, wave = c["lane"], c["wave"]
    experts, topk = c["rs"].experts, c["rs"].topk
    a = c["args"]
    # a Python bool: assigned inside the traced `if` below it would be
    # carried as one of the branch's results, which a bool cannot be
    early_bias = c["rs"].tuned or c.get("early_bias", False)
    if wave == 0:
        ept = experts // 64
        if const_expr(early_bias):
            # the bias in flight before the logits' wait
            bias = [ld_f32(a["bias"], lane + 64 * i) for i in range(ept)]
        # each logit's router part sums, added in part order (vLLM's gate: f32 out)
        assert ROUTER_PARTS == 4
        got = c["poll"](
            [
                (c["logit"], (t * experts + lane + 64 * i) * ROUTER_PARTS + h, 2)
                for i in range(ept)
                for h in (0, 2)
            ]
        )
        logits = []
        for i in range_constexpr(ept):
            parts = got[2 * i] + got[2 * i + 1]
            tot = fx.Float32(0.0)
            for p in range_constexpr(ROUTER_PARTS):
                tot = tot + parts[p].bitcast(fx.Float32)
            logits.append(tot)
        neg = fx.Float32(float("-inf"))
        vals, orig, idxs = [], [], []
        for i in range_constexpr(ept):
            e = lane + 64 * i
            sc = _score(logits[i])
            # aiter's NaN guards: a NaN score weighs 0 and never wins
            orig.append(fx.Float32(fx.isnan(sc).select(fx.Float32(0.0), sc)))
            b = bias[i] if early_bias else ld_f32(a["bias"], e)
            val = fx.max(sc + b, neg)
            vals.append(fx.isnan(val).select(neg, val))
            idxs.append(fx.Int32(e))
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            orig[p], orig[q] = sw.select(orig[q], orig[p]), sw.select(orig[p], orig[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        cursor = fx.Int32(0)
        total = fx.Float32(0.0)
        my_w, my_id = fx.Float32(0.0), fx.Int32(0)
        for k in range_constexpr(topk):
            cv, ci, co = fx.Float32(float("-inf")), fx.Int32(0), fx.Float32(0.0)
            for i in range_constexpr(ept):
                at = cursor == i
                cv, ci, co = (
                    at.select(vals[i], cv),
                    at.select(idxs[i], ci),
                    at.select(orig[i], co),
                )
            best = butterfly(cv, (32, 16, 8, 4, 2, 1), fx.max)
            ball = ballot((cv == best) & (cursor < ept))
            win = fx.Int32(
                (ball == fx.Int64(0)).select(fx.Int32(0), fx.Int32(fmath.cttz(ball)))
            )
            win_id = fx.Int32(rocdl.readlane(T.i32, ci.ir_value(), win.ir_value()))
            won = (cursor < ept) & (ci == win_id)
            mine_o = fx.Float32(won.select(co, fx.Float32(0.0)))
            w = fx.Int32(
                rocdl.readlane(
                    T.i32, mine_o.bitcast(fx.Int32).ir_value(), (win_id & 63).ir_value()
                )
            ).bitcast(fx.Float32)
            cursor = cursor + won.select(1, 0)
            total = total + w
            my_w = (lane == k).select(w, my_w)
            my_id = (lane == k).select(win_id, my_id)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


@traced
def stage_route_fast(c, t):
    """VLLM's topk_hash_softplus_sqrt for token t on wave 0 (f32 logits)."""
    lane, wave = c["lane"], c["wave"]
    experts, topk = c["rs"].experts, c["rs"].topk
    a = c["args"]
    # a Python bool: assigned inside the traced `if` below it would be
    # carried as one of the branch's results, which a bool cannot be
    early_bias = c["rs"].tuned or c.get("early_bias", False)
    # (``route_par``) wave 0 polls the logits and sums their parts, then a wave
    # a 64-expert chunk scores them, through LDS ``red`` (free past the router
    # stage) and back to wave 0's top-k: the scores' transcendental chains in
    # parallel, not six in series on one wave (one poll: a wave a chunk
    # polling would wait on the slowest wave's spin)
    par = c.get("route_par", False)
    lreg = c["rlogit"] if "rlogit" in c else c["logit"]
    ept = experts // 64
    assert ROUTER_PARTS == 4
    neg = fx.Float32(float("-inf"))

    def logit(parts):
        # each logit's router part sums, added in part order (vLLM's gate: f32 out)
        tot = fx.Float32(0.0)
        for p in range_constexpr(ROUTER_PARTS):
            tot = tot + parts[p].bitcast(fx.Float32)
        return tot

    def score(lg, b):
        # aiter's NaN guards: a NaN score weighs 0 and never wins
        sc = _score(lg)
        o = fx.Float32(fx.isnan(sc).select(fx.Float32(0.0), sc))
        val = fx.max(sc + b, neg)
        return fx.isnan(val).select(neg, val), o

    def poll_logits():
        return c["poll"](
            [
                (lreg, (t * experts + lane + 64 * i) * ROUTER_PARTS + h, 2)
                for i in range(ept)
                for h in (0, 2)
            ]
        )

    if const_expr(par):
        sl = c["red"]
        assert ept <= WAVES and 3 * experts <= 2 * WAVES * 64 * 4
        # the bias in flight before the logits' wait
        bw = ld_f32(a["bias"], lane + 64 * fx.min(wave, ept - 1))
        if wave < ept:
            # a wave a 64-expert chunk: its logits' poll, part sums and scores
            # in one go (a chunk landed early is scored while the rest wait)
            e = lane + 64 * wave
            got = c["poll"](
                [(lreg, (t * experts + e) * ROUTER_PARTS + h, 2) for h in (0, 2)]
            )
            v, o = score(logit(got[0] + got[1]), bw)
            # the top-k's order key here, on the scoring waves
            fx.ptr_store(_order_key(v).bitcast(fx.Float32), sl + e)
            fx.ptr_store(o, sl + (experts + e))
        gpu.barrier()
    if wave == 0:
        vals, orig, idxs = [], [], []
        if const_expr(par):
            # (keys: `_order_key` of the values, whose order and ties they keep)
            for i in range_constexpr(ept):
                vals.append(
                    fx.Float32(fx.ptr_load(sl + (lane + 64 * i))).bitcast(fx.Int32)
                )
                orig.append(fx.Float32(fx.ptr_load(sl + (experts + lane + 64 * i))))
                idxs.append(fx.Int32(lane + 64 * i))
        else:
            if const_expr(early_bias):
                # the bias in flight before the logits' wait
                bias = [ld_f32(a["bias"], lane + 64 * i) for i in range(ept)]
            got = poll_logits()
            for i in range_constexpr(ept):
                e = lane + 64 * i
                b = bias[i] if early_bias else ld_f32(a["bias"], e)
                v, o = score(logit(got[2 * i] + got[2 * i + 1]), b)
                vals.append(v)
                orig.append(o)
                idxs.append(fx.Int32(e))
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            orig[p], orig[q] = sw.select(orig[q], orig[p]), sw.select(orig[p], orig[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        if const_expr(par):
            # lane l: pick l % topk
            my_id, my_w, total = route_topk(vals, idxs, orig, lane, topk, ept)
        else:
            keys = [_order_key(v) for v in vals]
            cursor = fx.Int32(0)
            total = fx.Float32(0.0)
            my_w, my_id = fx.Float32(0.0), fx.Int32(0)
            for k in range_constexpr(topk):
                cv, ci, co = fx.Int32(_KEY_NEG_INF), fx.Int32(0), fx.Float32(0.0)
                for i in range_constexpr(ept):
                    at = cursor == i
                    cv, ci, co = (
                        at.select(keys[i], cv),
                        at.select(idxs[i], ci),
                        at.select(orig[i], co),
                    )
                best = _wave_max_key(cv)
                ball = ballot((cv == best) & (cursor < ept))
                win = fx.Int32(
                    (ball == fx.Int64(0)).select(
                        fx.Int32(0), fx.Int32(fmath.cttz(ball))
                    )
                )
                win_id = fx.Int32(rocdl.readlane(T.i32, ci.ir_value(), win.ir_value()))
                won = (cursor < ept) & (ci == win_id)
                mine_o = fx.Float32(won.select(co, fx.Float32(0.0)))
                w = fx.Int32(
                    rocdl.readlane(
                        T.i32,
                        mine_o.bitcast(fx.Int32).ir_value(),
                        (win_id & 63).ir_value(),
                    )
                ).bitcast(fx.Float32)
                cursor = cursor + won.select(1, 0)
                total = total + w
                my_w = (lane == k).select(w, my_w)
                my_id = (lane == k).select(win_id, my_id)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        if const_expr(par):
            # lane r topk + k stores copy r of pick k: two stores a lane, not
            # a pick's 2 ROUTE_COPIES in series on one lane
            if lane < ROUTE_COPIES * topk:
                r = udiv(lane, topk)
                at = (r * c["S"] + t) * 2 * topk + (lane - r * topk)
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
        else:
            if lane < topk:
                for r in range_constexpr(ROUTE_COPIES):
                    at = (r * c["S"] + t) * 2 * topk + lane
                    c["put"](c["route"], at, my_id)
                    c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


@traced
def load_route(c, tab):
    """Every token's (ids, weights) into LDS `tab`, then the union U of the ids
    (ascending): tab[2 S topk ..] = |U|, the experts of U, each (t, k)'s slot in
    U, each expert's slot, the picks in slot order (a slot's ascending) and each
    slot's first position (`RouteShape`).

    A pick a thread, no scan in series: each pick ORs its token's bit into its
    expert's token bitmap, so an expert's pick count is its bitmap's popcount,
    a slot's first position the counts of the experts below it (a wave's prefix
    sum; slots follow the experts ascending), and a pick's rank in its slot the
    bitmap's tokens below its own. The bitmaps are the same whatever order the
    ORs land in, so every CTA derives the same pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    if const_expr(c.get("route_fast", False)):
        # K2 at TP8, one token tile: every pick fits a wave
        route_table_one(c, tab)
        return
    # TP8: the prefix sums and lane 63's values without LDS round trips
    prefix = lane_prefix_dpp if rs.fast else lane_prefix
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch: a pass each was a round trip
    # each in series past 256 picks (48 rows: 5 us from the last route to the
    # table); a word past 2n re-reads the last and is not stored
    idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
    for i in range_constexpr(len(idxs)):
        if idxs[i] < 2 * n:
            fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # a chunk of 64 experts a wave (wave 0 alone through 6 chunks in series
    # was 3.3 us of the table's 5 at 48 rows): each chunk's own counts and
    # prefixes, its totals through LDS ``red`` (free here), then each chunk
    # past the totals of the chunks below it -- the serial walk's values
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
        count = count + popcount(word)
    ball = ballot(count != 0)
    # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
    incl = prefix(count, lane)
    tiles = mplan.pick_tiles(count)
    tincl = prefix(tiles, lane) if rs.multi else tiles
    if const_expr(rs.fast):
        totals = [popcount(ball), lane63(incl), lane63(tincl)]
    else:
        totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]  # n_u, first, tile0
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    # e afresh: hoisted, its address held a VGPR across the prefix sums (spill)
    e_at = fresh(e)
    if wave < chunks:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(fx.Int32(e), tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


@traced
def route_table_one(c, tab):
    """`load_route`'s table when every pick fits a wave (S topk <= 64), on
    wave 0 alone: the CTA's one poll of its route copy (each pick's (id,
    weight) into lane `pick`) and the picks sorted by (expert, pick) as keys
    expert << 6 | pick, no bitmaps or scans across the experts. A pick's
    rank is the count of the keys below its own: the keys as 16 bits two to
    an LDS word, every lane reading all the words, two compares an op (bit
    15 of a 16-bit difference: the key below). Then the keys in rank order
    (ds_permute) are the picks in slot order, a slot's first where its
    expert differs from the position below's, and a position's slot the
    firsts up to it. The picks of an expert sort by their tokens, as the
    bitmaps ordered them, so the table is `load_route`'s word for word
    (its internal words aside: the experts' slots and bitmaps; the keys'
    words use the bitmaps')."""
    s, lane = c["S"], c["lane"]
    rs = c["rs"]
    topk, max_u = rs.topk, rs.max_u
    n = s * topk
    assert n <= 64 and not rs.multi
    # a key below 2^15 (and 0x7FFF, past the picks, above them); the keys'
    # 64 words in the bitmaps'
    assert rs.experts * 64 <= 0x7FFF and MASK_WORDS * rs.experts >= 64
    base = 2 * n
    wave = uniform(c["wave"])
    live = lane < n
    if wave == 0:
        p = fx.min(lane, n - 1)
        t = udiv(p, topk)
        k = p - t * topk
        at = c["bid"] % ROUTE_COPIES * base + t * (2 * topk) + k
        got = c["poll"]([(c["route"], at, 1), (c["route"], at + topk, 1)])
        eid = got[0][0]
        key = live.select((eid << 6) | lane, fx.Int32(KEY_DEAD))
        # an even lane writes its key and the next lane's (row_shl:1) as a
        # word, an odd lane a spare word; one LDS round trip for all words
        k16 = live.select(key, fx.Int32(0x7FFF))
        nxt = fx.Int32(update_dpp_i32(fx.Int32(0x7FFF), k16, 0x101, 0xF, 0xF, False))
        kw = tab + rs.mask0
        fx.ptr_store(k16 | (nxt << 16), kw + (((lane & 1) << 5) + (lane >> 1)))
        kd = pk16(k16 | (k16 << 16))
        words = [pk16(fx.ptr_load(kw + w)) for w in range((n + 1) // 2)]
        rocdl.sched_barrier(0)
        sh = pk16(fx.Int32(0x000F000F))
        ones = pk16(fx.Int32(0x00010001))
        # four independent sums (v_dot2: a word's two compares at once)
        accs = [fx.Int32(0) for _ in range(4)]
        for w in range_constexpr((n + 1) // 2):
            below = arith.shrui(arith.subi(words[w], kd), sh)
            acc = rocdl.udot2(T.i32, below, ones, accs[w % 4].ir_value(), clamp=False)
            accs[w % 4] = fx.Int32(acc.result)
        # a dead lane keeps its own position (past the picks): a permutation
        rank = live.select((accs[0] + accs[1]) + (accs[2] + accs[3]), lane)
        sk = ds_permute(rank * 4, key)
        # the key a position below (lane 0: none, a slot's first anyway)
        kb = fx.Int32(update_dpp_i32(fx.Int32(KEY_DEAD), sk, 0x138, 0xF, 0xF, False))
        e = sk >> 6
        first = (lane == 0) | (e != (kb >> 6))
        fb = ballot(first & live)
        slot = mbcnt(fb) + first.select(fx.Int32(0), fx.Int32(-1))
        if live:
            fx.ptr_store(eid, tab + (t * 2 * topk + k))
            fx.ptr_store(got[1][0], tab + (t * 2 * topk + topk + k))
            pk = sk & 63
            fx.ptr_store(pk, tab + (rs.order0 + lane))
            fx.ptr_store(slot, tab + (base + 1 + max_u + pk))
            if first:
                fx.ptr_store(e, tab + (base + 1 + slot))
                fx.ptr_store(lane, tab + (rs.first0 + slot))
            if lane == 0:
                n_u = popcount(fb)
                fx.ptr_store(n_u, tab + base)
                fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_u))
    gpu.barrier()


KEY_DEAD = 0x7FFFFFFF  # a lane past the picks: above every key


def pk16(x):
    """An i32 as two 16-bit lanes (<2 x i16>)."""
    return llvm.bitcast(T.i16x2, fx.Int32(x).ir_value())


def ds_permute(addr, v):
    """Forward lane permute (ds_permute_b32): lane addr / 4 (mod 64) receives
    this lane's v (a lane no other names: 0)."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ds.permute",
            [fx.Int32(addr).ir_value(), fx.Int32(v).ir_value()],
            [],
            [],
        )
    )


def mbcnt(bal):
    """How many lanes of ballot `bal` are below this lane (v_mbcnt)."""
    lo = rocdl.mbcnt_lo(T.i32, fx.Int32(bal).ir_value(), fx.Int32(0).ir_value())
    return fx.Int32(rocdl.mbcnt_hi(T.i32, fx.Int32(bal >> 32).ir_value(), lo))


# (DPP control, row mask): row_shr 1, 2, 4, 8 (a row's inclusive sums: a lane
# with no source in its row adds the identity), then row_bcast:15 into rows 1
# and 3 and row_bcast:31 into rows 2 and 3 (the rows below)
_SCAN_DPP = (
    (0x111, 0xF),
    (0x112, 0xF),
    (0x114, 0xF),
    (0x118, 0xF),
    (0x142, 0xA),
    (0x143, 0xC),
)


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


def lane_prefix_dpp(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending: VALU steps only
    (`lane_prefix`'s ds_bpermute round trips are 6 in series on the ug's
    path)."""
    incl = fx.Int32(v)
    for ctrl, rows in _SCAN_DPP:
        incl = incl + fx.Int32(
            update_dpp_i32(fx.Int32(0), incl, ctrl, rows, 0xF, False)
        )
    return incl


def lane63(v):
    """Lane 63's value of v (uniform)."""
    return fx.Int32(
        rocdl.readlane(T.i32, fx.Int32(v).ir_value(), fx.Int32(63).ir_value())
    )


# ---------------------------------------------------------------- shared ug
def _silu_mul(g, u):
    """VLLM's silu_and_mul_with_clamp (the shared expert's): gate min limit,
    up clamped; silu = g / (1 + expf(-g)) rounded to bf16, then times up."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fx.Float32(fmath.exp(-g))))
    return act * u


@traced
def stage_shared(c, task, gops, t0, n, uops=None):
    """Gate rows 16 task .. (weights `gops`), up rows 576 + 16 task .. against
    tokens t0 .. t0 + n (their x in LDS; `n` traced: a tile a CTA picks at run
    time) -> bf16 -> silu x up -> SMID; an odd task then quantizes its group of
    32 (`smid_quant`)."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    rows = None if isinstance(n, int) else n
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, gops, rows=rows)
    gpu.barrier()
    gate = fx.Float32(0.0)
    if tid < ROWS * n:
        gate = row_sum(red, tid % ROWS, tid // ROWS)
    gpu.barrier()
    if const_expr(uops is None):
        uops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, d.shared_tasks + task, row_major=True
        )
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, uops, rows=rows)
    gpu.barrier()
    if tid < ROWS * n:
        r = tid % ROWS
        t = plus(t0, tid // ROWS)
        up = row_sum(red, r, tid // ROWS)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        fx.ptr_store(v, c["pair"] + tid)
    gpu.barrier()
    if task % 2 == 1:
        smid_quant(c, task, t0, n)
    gpu.barrier()


@traced
def smid_quant(c, task, t0, n):
    """Odd shared task `task`: its 16 columns (LDS `pair`) and the even
    task's (SMID) are a quantize_fp8 group of 32 (amax floored 1e-4, the ceil
    code) -> SMQ / SMC, a thread a token. Once here, not in each of the 256 CTAs
    whose down stage reads them: that took a down CTA 14 us at 48 rows."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        got = c["poll"](
            [(c["smid"], t * sh + (task - 1) * ROWS + r, 1) for r in range(ROWS)]
        )
        vals = [got[r][0].bitcast(fx.Float32) for r in range(ROWS)] + [
            fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)
        ]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        for w in range_constexpr(8):
            word = fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            c["put_words"](c["smq"], t * (sh // 4) + g * 8 + w, [word])
        c["put_words"](c["smc"], t * (sh // 32) + g, [code])


# ---------------------------------------------------------------- routed ug
@traced
def gemv_fp4_pair(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, scale_cols, col):
    """Tiles rg0 and rg0 + 1 (16 rows each, one 32-row scale block) of expert
    e's (16, 16)-preshuffled MXFP4 weight [n_rows, k] times 16 MXFP8 rows in
    LDS, over this wave's K slice `ks` (`ug_rounds`) -> both tiles' partial
    C, a Vector of 8 (rows 4 (lane / 16) .., column lane % 16, whose LDS row is
    `col`). Each B operand read from LDS feeds both tiles' MFMAs: the waves of
    a task share x, so a wave a tile over all of K read it once a tile.
    """
    lane, wave = c["lane"], c["wave"]
    tuned = c["rs"].tuned
    sl = c["wsl"] + wave * wsl_words(c["d"])
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(k, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    # rounds whose loads are in flight past the one computing: a quarter's
    # 2-step rounds two (the draft's 20 rows: -0.5 us)
    ahead = slices // 2
    ops = [
        fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[q])
        for q in range(min(ahead, len(rounds)))
    ]
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[r]
        fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sas = [
            [
                lds_u8(
                    sl,
                    scale_index(
                        t * 16 + lane % 16,
                        (st0 + i) * 4 + lane // 16,
                        scale_cols,
                        tuned,
                    )
                    - 128 * sc0,
                    tuned,
                )
                for i in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col)
        if const_expr(r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def ug_rounds(k, ks, slices):
    """K slice `ks` of `slices`' rounds (first step of the scales loaded,
    first step, steps, steps of scales loaded); `ks` traced: the steps are.
    Halves: the 8-step scale blocks 2 r + ks, the odd block left split 4 + 4,
    so both run k / 256 steps. Quarters: steps 8 i + 2 ks, + 1 of each block
    i, a round loading only their scales (the shuffled layout keeps 2 steps'
    together: a dword a lane, where the whole block was 4)."""
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2
    rounds = [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]
    if blocks % 2:
        last = (blocks - 1) * 8
        rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps):
    """`gemv_fp4_pair`'s loads of a round: the scales of steps sc0 .. sc0 +
    sc_steps (of the tiles' 32-row block: 128 bytes a step, sc_steps / 2 dwords
    a lane) and both tiles' weight operands of steps st0 .. st0 + n. Loads
    only."""
    lane = c["lane"]
    block = udiv(e * n_rows + rg0 * 16, 32, c["rs"].tuned) * (scale_cols * 8)
    words = sc_steps // 2
    sv = bo.buffer_load(
        rsrc(ws),
        block + 32 * sc0 + lane * words,
        vec_width=words,
        dtype=T.i32,
        cache_modifier=CM_NT,
    )
    sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n) for t in range(2)]


def scale_block_loads(c, ws, first_row, scale_cols, live=None):
    """The loads of the 32-row e8m0 block holding `first_row`: in aiter's
    shuffle_scale order a block is contiguous (both 16-row halves, all of K), so
    a few 16-byte loads a lane fetch it, where a byte load a K step doubled the
    stage's load instructions and bound it by their issue (2026-09-29, ug). A
    lane past the block re-reads its last 16 bytes."""
    lane = c["lane"]
    words = scale_cols * 8
    block = udiv(first_row, 32, live is not None) * words
    return [
        fx.Vector(
            bo.buffer_load(
                oob_rsrc(ws, live),
                oob(live, block + fx.min(256 * i + lane * 4, words - 4)),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range((words + 255) // 256)
    ]


def down_scale_words(d) -> int:
    """A down tile's 32-row scale block in LDS: `scale_block_store` writes
    whole 256-word rounds."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """A wave's LDS scale words: an ug batch's 256, or a down round's blocks --
    a (task, slot) each, `DOWN_R_MAX` at most (`stage_down`)."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def scale_block_store(c, svs, sl):
    """`scale_block_loads`' words -> this wave's LDS block `sl`
    (`down_scale_words`; a lane past the block writes past it, inside it)."""
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(sl, local_row, lane, st0, blk, scale_cols):
    """K steps st0 .. st0 + blk's scale bytes of this lane's row from a 32-row
    scale block in LDS (`local_row` its row in the block). An even step and
    the next are bytes 2 apart of one word (`scale_index`'s d): a read a
    pair, not a step (down: 3 reads a slot, not 5)."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index(local_row, (st0 + i) * 4 + lane // 16, scale_cols)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + idx // 4)
        out.append((word >> (idx % 4 * 8)) & 0xFF)
    return out


def lds_scales_half(sl, half, lane, blk):
    """`lds_scales(sl, half * 16 + lane % 16, lane, 0, blk, cols)` bit for bit:
    step i's byte is byte (i % 2) * 2 + half of word 64 (i // 2) + 16 (lane >>
    4) + (lane & 15), an immediate offset from one lane address."""
    at = sl + ((lane >> 4) * 16 + (lane & 15))
    sh = half * 8
    out, word = [], None
    for i in range(blk):
        if i % 2 == 0:
            word = fx.ptr_load(at + (i // 2) * 64)
        out.append((word >> ((i % 2) * 16 + sh)) & 0xFF)
    return out


def task_half(task):
    """`task % 2` of a task id >= 0 (traced: a mask, not a signed remainder)."""
    return task % 2 if isinstance(task, int) else task & 1


def lds_u8(ptr, i, sm=False):
    """Byte `i` of LDS words `ptr` (`sm`: `udiv`'s shifts and masks)."""
    return (fx.ptr_load(ptr + udiv(i, 4, sm)) >> (umod(i, 4, sm) * 8)) & 0xFF


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None, live=None):
    """The weight operands of expert e's 16-row tile rg, K steps st0 .. st0 +
    blk: loads only, nothing waits on them here. `k_real`: a lane whose 32
    columns lie past it (zero weights) reads its row group's first lane's
    address instead (no extra traffic) and holds zero."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4  # dwords: expert e
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
            real = (st0 + i) * 128 + lane // 16 * 32 < k_real
            at = real.select(lane * 4, lane % 16 * 4)
        else:
            at = lane * 4
        v = fp4_tile_load(oob_rsrc(w, live), base, rg, k, st0 + i, at, live)
        if const_expr(past):
            v = fx.Vector.from_elements(
                [real.select(v[q], fx.Int32(0)) for q in range(4)], fx.Int32
            )
        out.append(v)
    return out


def fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col):
    """`accs` (two tiles') chained through `n` K steps from st0 against MXFP8
    rows in LDS (column lane % 16: row `col`): a step's B operand loaded once
    for both tiles' MFMAs."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = udiv(lane, 16, c["rs"].tuned)
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP8)
    return accs


def fp8_operand(halves):
    """A lane's MXFP8 MFMA operand of a K step: its two 16-byte halves (K
    16 j .. and 64 + 16 j .. of the step, j = lane / 16)."""
    return fx.Vector.from_elements(
        [fx.Vector(h).bitcast(fx.Int32)[d] for h in halves for d in range(4)],
        fx.Int32,
    )


def down_lds_words(n):
    """A down wave's LDS block of n words: `scale_block_store` writes whole
    256-word rounds."""
    return -(-n // 256) * 256


def st_dev(v, region, i):
    """Word i of scratch `region` (plain words, not tagged pairs) at device
    scope: past the per-XCD L2, so another CTA reads it after the flag."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


def ug_slices(c):
    """The K slices of an ug GEMV's waves: the spread ug's quarters
    (`stage_ug_spread`), else the route shape's (`RouteShape.ug_k_slices`)."""
    return c.get("ug_slices") or c["rs"].ug_k_slices


@traced
def take_ug_task(c):
    """This CTA's next ug task past the first round, from the launch's queue
    (`ugq`, a word a tag, counting from 0): the CTAs that ran a shared,
    router or route task come to it late and so take fewer, where a fixed
    placement gave every CTA the same count and down waited on theirs. A
    task's result is the same whichever CTA runs it."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(fx.Int32(task), c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@traced
def stage_ug(c, task):
    """One token tile: slot task // ug_parts of U (`RouteShape.ug_parts`), the
    `ug_groups` FP4 groups of intermediate columns from 32 ug_groups (task %
    ug_parts) (`ug_wave_pair`); then silu x up, rounded to bf16, and the
    MXFP8 requant of each token's 32 values of a group -> MID (the stage-1
    epilogue and the stage-2 input quant). Past one: `stage_ug_tile`."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts, tuned = rs.ug_parts, rs.tuned
    u = udiv(task, ug_parts, tuned)
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        # the slot's picks, a column each (a column past them repeats the last);
        # every token's row is in LDS: a column reads its pick's token's
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(umod(lane, 16, tuned), count - 1))
        ug_pass(
            c,
            e,
            umod(task, ug_parts, tuned) * rs.ug_groups,
            first,
            count,
            udiv(pick, rs.topk, tuned),
        )
        if const_expr(not rs.down_y):
            publish(c["put"], c["ugf"], task, 1, tid == 0)
    gpu.barrier()


def ug_wave_pair(c, part0):
    """This wave's share of an ug task from group `part0`: group p of its
    `ug_groups` (wave / (2 slices)), its 16-column half bb = wave % 2 -- w13's
    gate tile 2 b and up tile 2 b + 1 (aiter GUGU interleaves them a 16-row
    tile; b = 2 (part0 + p) + bb), one 32-row scale block -- over K slice ks =
    wave / 2 % slices (`gemv_fp4_pair`): (p, 2 b, ks, whether the group is in
    the real width)."""
    wave, slices, tuned = c["wave"], c["rs"].ug_k_slices, c["rs"].tuned
    p = udiv(wave, 2 * slices, tuned)
    b = (part0 + p) * 2 + umod(wave, 2, tuned)
    two_b = 2 * b
    return (
        p,
        two_b,
        umod(udiv(wave, 2, tuned), slices, tuned),
        part0 + p < c["d"].inter_real // UG_PART,
    )


def ug_red_slot(rs, p, bb, ks, t):
    """RED's 64-lane slot of an ug task's partial C: group p, half bb, K slice
    ks, gate (t 0) or up (t 1)."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Vs summed as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_tile_task(c, task):
    """Past one token tile, ug task `task`: its slot's expert, its first
    group, and its pick tile's first pick and the picks from it."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    if const_expr(GFX942):
        # A gfx942 task takes its pick tile's picks only, TILE (6) at most. The
        # slot's picks past them belong to the slot's next tiles: their x rows
        # are not in this task's LDS tile, and their tasks write their MID
        # rows. On gfx950 a pick tile has an MFMA's 16 picks, and every use of
        # count below already stops at 16, so the gfx950 path runs without
        # this clamp.
        count = fx.min(count, fx.Int32(TILE))
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@traced
def stage_ug_tile(c, task, total):
    """Past one token tile: ug task `task` of `total` (a pick tile of its
    slot), then the next task from the queue (`take_ug_task`). No next task's
    weights prefetched under this one: held across its epilogue and gather they
    spilled the merged K2 (S = 24 / 48), and without them it ran faster."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    ctas = c["rs"].ctas
    nxt = (total > ctas).select(take_ug_task(c) + ctas, total)
    if const_expr(not c["rs"].down_y):
        # the epilogue's MID stores done before the flag
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["ugf"], task, 1)
    return nxt


@traced
def ug_pass(c, e, part0, first, count, col):
    """An ug task's GEMV and epilogue for the slot's picks first .. first +
    min(count, TILE) (column lane % 16's x in LDS row `col`)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    # a group past the real width (the padding to inter) has zero weights:
    # its GEMV is zero unread, and the epilogue still writes its zero MID
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if const_expr(GFX942):
        gemv_942 = gemv_fp4_pair_fast if rs.fast else gemv_fp4_pair_942
        if real:
            acc = gemv_942(
                c,
                a["w13"],
                a["w13_s"],
                e,
                2 * d.inter_real,
                HIDDEN,
                rg0,
                ks,
                c["xl"],
                c["xsl"],
                col,
            )
        if const_expr(c.get("ug_mark") is not None):
            c["ug_mark"](0)
    elif real:
        acc = gemv_fp4_pair(
            c,
            a["w13"],
            a["w13_s"],
            e,
            2 * d.inter,
            HIDDEN,
            rg0,
            ks,
            c["xl"],
            c["xsl"],
            HIDDEN // 32,
            col,
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, umod(wave, 2, rs.tuned), ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()
    if const_expr(c.get("ug_mark") is not None):
        c["ug_mark"](1)
    # thread (p, j, i): group p, the slot's pick j, intermediate column
    # 32 part + i, a pass of THREADS at a time; a group's 32 threads stay
    # lane-aligned
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


@traced
def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """MXFP8 rows `token_of(j)`, j < `live` (<= TILE; traced or int), of
    scratch `words_mb` / `codes_mb` into LDS rows j of `xl` / `xsl`:
    the first `live` lanes wait on their token's X8RDY, then plain 16-byte
    loads (half the bytes of the tagged pairs a poll would read)."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    tuned = c["rs"].tuned
    batched = tuned or (c["push_bases"] is not None and not GFX942)
    if const_expr(batched and isinstance(live, int)):
        load_x8_rows_all(c, words_mb, codes_mb, xl, xsl, token_of, live)
        gpu.barrier()
        return
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-TILE * quads // THREADS)):
            q = tid + THREADS * i
            row = udiv(q, quads, tuned)
            if (q < TILE * quads) & (row < live):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + umod(q, quads, tuned) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(
                    v, dst + (row * lds_row(width) + umod(q, quads, tuned) * 4)
                )
    gpu.barrier()


@traced
def load_x8_rows_all(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """`load_x8_rows` of every token (`live` a Python int): every load
    issued before the first store, not one round trip a branch in series."""
    tid = c["tid"]
    got = []
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-live * quads // THREADS)):
            q = fx.min(tid + THREADS * i, live * quads - 1)
            at = token_of(udiv(q, quads)) * width + umod(q, quads) * 4
            v = ld_vec(c[mb].value, at, 4, cm=CM_DEV)
            got.append((tid + THREADS * i, udiv(q, quads), v, dst, width, quads))
    for gi in range_constexpr(len(got)):
        q, row, v, dst, width, quads = got[gi]
        if q < live * quads:
            fx.ptr_store(v, dst + (row * lds_row(width) + umod(q, quads) * 4))


def gather_x8r(c, first, count):
    """The X8R rows and codes of the slot's picks first .. first +
    min(count, TILE) into LDS rows 0 .. (only those rows: an ug pass reads a
    pick's row, the columns past them repeat the last one's)."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        pick = c["rs"].pick_at(tab, first + fx.min(j, count - 1))
        return udiv(pick, topk, c["rs"].tuned)

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@traced
def ug_epilogue(c, part0, idx, first, count):
    """Thread `idx`'s value of an ug task: silu x up of its (group, pick j,
    column), the group's MXFP8 scale, its byte of MID (the pick's row, `first`
    + j in the pick order)."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols, tuned = rs.tile_picks, rs.tuned
    if idx < rs.ug_groups * cols * UG_PART:
        p = udiv(idx, cols * UG_PART, tuned)
        part = part0 + p
        t = udiv(umod(idx, cols * UG_PART, tuned), UG_PART, tuned)
        i = umod(idx, UG_PART, tuned)
        tile = udiv(i, 16, tuned)
        r = umod(i, 16, tuned)
        if const_expr(GFX942):
            g, up = ug_gate_up_942(red, rs, p, tile, r, t)
        else:
            at = (16 * udiv(r, 4, tuned) + t) * 4 + umod(r, 4, tuned)
            g, up = [
                pairwise_sum(
                    [
                        fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, t) * 64 * 4 + at)
                        for ks in range(rs.ug_k_slices)
                    ]
                )
                for t in range(2)
            ]
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        # the stage-1 kernel stores the intermediate as bf16; the stage-2 input
        # quant (fused_mx_quant_moe_sort) makes it MXFP8: amax floored 1e-10,
        # the ceil code, x / scale clamped, RNE
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        row = first + t
        if const_expr(GFX942):
            ug_mid_store_942(c, d, q8, code, part, i, row, t < count)
        else:
            nb = [
                lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(
                    fx.Float32
                )
                for q in range(1, 4)
            ]
            # 4 threads' bytes -> one word
            word = fp8_pack4(q8, *nb)
            if const_expr(rs.down_y):
                # tagged pairs: the down unit polls the rows, no flag (`run_down_y`)
                if (umod(i, 4, tuned) == 0) & (t < count):
                    at = row * d.mid_words + part * 8 + udiv(i, 4, tuned)
                    c["put_words"](c["mid"], at, [word])
                if (i == 0) & (t < count):
                    c["put"](c["mids"], mid_code_index(d, row, part, tuned), code)
            else:
                if (umod(i, 4, tuned) == 0) & (t < count):
                    st_dev(
                        word,
                        c["mid"],
                        row * d.mid_words + part * 8 + udiv(i, 4, tuned),
                    )
                if (i == 0) & (t < count):
                    st_dev(code, c["mids"], mid_code_index(d, row, part, tuned))


# ---------------------------------------------------------------- gfx942 routed
# K blocks of 32 a gfx942 ug round, and the rounds whose loads are in flight
# past the one computing. ``weights942.codes_tile_rounds`` stores the w13
# codes in rounds of UG_ROUND_942 blocks, so the two must change together.
UG_ROUND_942 = 8
UG_AHEAD_942 = 2
# TP8 (`gemv_fp4_pair_fast`): the rounds whose loads are in flight past the
# one computing: the folded path's (20 VGPRs of loads a round), and the exact
# path's (32 a round). The exact path takes the rare row halves the fold
# cannot (`weights942.fold_bases`); one round ahead keeps the kernel with
# both paths in 256 VGPRs at every width (two spill at width 1).
UG_FOLD_AHEAD_942 = 2
UG_EXACT_AHEAD_942 = 1
# The rounds of an own item's loads `ug_item_prologue` issues ahead of the
# wave's split rounds: one. Their loads queue behind these (vmcnt in order),
# so with two the split rounds' puts, the fixers and the late columns land
# later.
UG_PRO_AHEAD_942 = 1
# The spread ug's zero B operand words (`ug_zero_b`): an item's K quarter, 8
# words a K block.
UGZ_WORDS = HIDDEN // 32 // UG_QUARTERS * 8
# A split round's UGP pairs (`ugp_pair`): 2 tiles x TILE columns x 4 K chunks
# x 4 values.
UGP_PAIRS = 2 * TILE * 4 * 4


def ug_load_bases_942(c, e, n_rows, k, rg0, kb0):
    """The lane offsets (dwords) of a gfx942 ug GEMV's weight and folded code
    loads from K block kb0 (a multiple of UG_ROUND_942) of tile rg0 of expert
    e (`ug_weight_loads_942`, `ug_fold_code_loads_942`): a VGPR each, once a
    GEMV. The tiles' and rounds' steps from them are constants, which the
    loads take in their scalar and immediate offsets: a round's loads cost
    no VALU."""
    lane = c["lane"]
    kd, kc = k // 8, k // 32
    tile_row = e * n_rows + rg0 * 16
    # A 64-byte step of a tile's 16 rows is 256 dwords, and block kb0 starts
    # step kb0 / 4.
    wb = fresh(tile_row * kd + 4 * lane) + kb0 * 64
    cb = fresh(tile_row * (kc // 4) + (UG_ROUND_942 // 4) * (lane % 16)) + kb0 * 4
    return wb, cb


def ug_weight_loads_942(c, w, wb, k, r):
    """gfx942 ug: round r's weight loads (`UG_ROUND_942` K blocks from block
    kb0 + UG_ROUND_942 r, `ug_load_bases_942`' wb) for tiles rg0 and rg0 + 1
    of expert e's MXFP4 weight: [experts * n_rows, k / 2] bytes in
    `weights942.fp4_tile_major` order, each dword fold-encoded
    (`weights942.fp4_fold_encode`). A lane (row lane % 16 of a tile, K chunk
    j = lane / 16) needs a dword a block, the 8 e2m1 of K 32 b + 8 j .. + 8,
    and gets the dwords of 4 blocks with one 16-byte load. The 64 lanes of
    such a load read 1 KB that is contiguous. Loads only."""
    kd = k // 8
    wds = []
    for t in range_constexpr(2):
        # tile t: 16 rows on; round r: UG_ROUND_942 / 4 steps on
        so = (t * 16 * kd + r * UG_ROUND_942 * 64) * 4
        steps = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(w),
                    wb + 256 * m,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                    soffset_bytes=so,
                )
            )
            for m in range(UG_ROUND_942 // 4)
        ]
        wds.append([fx.Int32(steps[b // 4][b % 4]) for b in range(UG_ROUND_942)])
    return wds


def ug_code_base_942(c, e, n_rows, k, rg0, kb0):
    """`ug_code_loads_942`' lane offset (dwords), as `ug_load_bases_942`."""
    kc = k // 32
    tile_row = e * n_rows + rg0 * 16
    # A round of a tile's codes is 16 rows x UG_ROUND_942 bytes, which is 4
    # UG_ROUND_942 dwords, and lane group j's rows start UG_ROUND_942 j dwords
    # into it.
    return fresh(tile_row * (kc // 4) + UG_ROUND_942 * (c["lane"] // 16)) + kb0 * 4


def ug_code_loads_942(c, ws, sb, k, r):
    """The exact path's codes of round r (`ug_weight_loads_942`; sb:
    `ug_code_base_942`): e8m0 codes [experts * n_rows, k / 32] in
    `weights942.codes_tile_rounds` order. A lane loads the round's codes of
    rows 4 j .. 4 j + 3 of each tile, the rows of its accumulator values,
    which are 4 UG_ROUND_942 contiguous bytes."""
    kc = k // 32
    per_row = UG_ROUND_942 // 4
    scs = []
    for t in range_constexpr(2):
        so = (t * 16 * (kc // 4) + r * UG_ROUND_942 * 4) * 4
        words = []
        for h in range_constexpr(per_row):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(ws),
                    sb + 4 * h,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                    soffset_bytes=so,
                )
            )
            words += [fx.Int32(v[i]) for i in range(4)]
        scs.append([words[q * per_row : (q + 1) * per_row] for q in range(4)])
    return scs


def ug_fold_code_loads_942(c, ws, cb, k, r):
    """The folded path's codes of round r (cb: `ug_load_bases_942`): the
    UG_ROUND_942 codes of the lane's A operand row (row lane % 16 of each
    tile), 8 contiguous bytes of the same `codes_tile_rounds` copy."""
    kc = k // 32
    cws = []
    for t in range_constexpr(2):
        so = (t * 16 * (kc // 4) + r * UG_ROUND_942 * 4) * 4
        v = fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                cb,
                vec_width=UG_ROUND_942 // 4,
                dtype=T.i32,
                cache_modifier=CM_NT,
                soffset_bytes=so,
            )
        )
        cws.append([fx.Int32(v[i]) for i in range(UG_ROUND_942 // 4)])
    return cws


def ug_fold_bases_942(c, ws, e, n_rows, k, rg0, half):
    """The fold bases of tiles rg0 and rg0 + 1 for K half `half`
    (`weights942.fold_copy`: past the codes, 16 FOLD_HALVES bytes a tile, its
    16 rows' bases of half 0, then of half 1): (the dword holding the base
    of the lane's A operand row, byte lane % 4 (`fold_base_a`), the dword of
    its accumulator rows' bases 4 j .. 4 j + 3) a tile. A base of `FOLD_NONE`
    marks a row half the fold cannot take. Loads only."""
    lane = c["lane"]
    j = lane // 16
    r = lane % 16
    tail = c["rs"].experts * n_rows * (k // 32) // 4
    tile = 4 * FOLD_HALVES  # a tile's dwords
    # tile rg0's dwords; tile rg0 + 1's `tile` on, in the loads' immediates
    at = fresh((e * (n_rows // 16) + rg0) * tile + half * 4) + tail
    ar, aj = at + r // 4, at + j
    ba, bq = [], []
    for t in range_constexpr(2):
        ba.append(
            fx.Int32(bo.buffer_load(rsrc(ws), ar + tile * t, vec_width=1, dtype=T.i32))
        )
        bq.append(
            fx.Int32(bo.buffer_load(rsrc(ws), aj + tile * t, vec_width=1, dtype=T.i32))
        )
    return ba, bq


def fold_base_a(c, word):
    """The base of the lane's A operand row from its `ug_fold_bases_942`
    dword."""
    return (word >> (8 * (c["lane"] % 4))) & 0xFF


def gemv_942_prologue(c, w, ws, e, n_rows, k, rg0, ks, ahead=UG_FOLD_AHEAD_942):
    """`gemv_fp4_pair_fast`'s loads ahead of its path branch: the folded
    path's first `ahead` rounds' weights and codes, then the fold bases --
    (bases, weights, codes, `ug_load_bases_942`). Loads only: a caller may
    issue them ahead of other work (`stage_ug_spread`); the GEMV issues the
    rest of its first rounds."""
    slices = ug_slices(c)
    per = k // 32 // slices
    # (a K slice within one K half: one fold base a row)
    assert per % UG_ROUND_942 == 0 and slices % 2 == 0, (k, slices)
    kb0 = ks * per
    first = min(ahead, per // UG_ROUND_942)
    wb, cb = ug_load_bases_942(c, e, n_rows, k, rg0, kb0)
    wops = [ug_weight_loads_942(c, w, wb, k, r) for r in range(first)]
    cops = [ug_fold_code_loads_942(c, ws, cb, k, r) for r in range(first)]
    bases = ug_fold_bases_942(c, ws, e, n_rows, k, rg0, ks // (slices // 2))
    return bases, wops, cops, (wb, cb)


@traced
def gemv_fp4_pair_fast(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, col, pro=None):
    """gfx942 `gemv_fp4_pair`: tiles rg0 and rg0 + 1 of expert e's MXFP4
    weight against up to TILE MXFP8 rows in LDS over this wave's K slice
    `ks` -> both tiles' partial C, a Vector of 8 (tile t's rows
    4 (lane / 16) + q, column lane % 16, whose LDS row is `col`). The
    activations hold each 8-value chunk even K first (`put_mxfp8_group`).
    A block's B operand and code, read once from LDS, feed both tiles' MFMAs.
    A wave whose 32 rows all have a fold base for its K half runs the folded
    path (`ug_gemv_fold_942`), any other the exact one (`ug_gemv_exact_942`):
    the same sums, a wave-uniform branch. `pro`: its `gemv_942_prologue`,
    issued already. `c["fold_pro"]`: the prologue loads the folded path's
    first rounds with the bases, one round trip less (at one token tile;
    past it those kernels spill, and the path loads its rounds itself)."""
    slices = ug_slices(c)
    per = k // 32 // slices
    assert per % UG_ROUND_942 == 0, (k, slices)
    kb0 = ks * per
    # the lane's B operand row in dword pairs from xl (its 8-byte loads'
    # alignment stays in sight of LLVM): its LDS row `col`, or for a lane
    # whose column no pick reads, the zero words (`ug_zero_b`)
    x_row = lds_row(k // 4)
    assert x_row % 2 == 0, x_row
    xb = col * (x_row // 2)
    live = c.get("ug_live")
    if const_expr(live is not None):
        assert c["ugz_off"] % 2 == 0, c["ugz_off"]
        xb = live.select(xb, fx.Int32(c["ugz_off"] // 2) - kb0 * 4)
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    # The folded path's first rounds (`fold_pro`), then the bases, all
    # before the bases decide the path. The exact path loads its own rounds.
    if pro is None:
        ahead = UG_FOLD_AHEAD_942 if c.get("fold_pro", False) else 0
        pro = gemv_942_prologue(c, w, ws, e, n_rows, k, rg0, ks, ahead)
    (ba, bq), wops, cops = pro[:3]
    # the loads' lane offsets: the prologue's, or for a prologue issued
    # ahead of other work (`ug_item_prologue`), their own, not held across
    # that work
    lb = pro[3] if len(pro) > 3 else ug_load_bases_942(c, e, n_rows, k, rg0, kb0)
    # every load out before the wait on the bases
    rocdl.sched_barrier(0)
    ba = [fold_base_a(c, a) for a in ba]
    if ballot((ba[0] == FOLD_NONE) | (ba[1] == FOLD_NONE)) == 0:
        acc = ug_gemv_fold_942(
            c, w, ws, e, n_rows, k, rg0, kb0, xl, xsl, col, xb, wops, cops, lb, ba, bq
        )
    else:
        acc = ug_gemv_exact_942(
            c, w, ws, e, n_rows, k, rg0, kb0, xl, xsl, col, xb, lb[0]
        )
    return acc


def ug_gemv_fold_942(
    c, w, ws, e, n_rows, k, rg0, kb0, xl, xsl, col, xb, wops, cops, lb, ba, bq
):
    """The folded gfx942 ug GEMV: each block's E8M0 code of a lane's A
    operand row goes into the FP4 -> FNUZ tables as the exponent offset
    code - base (`fold_tables`), so the MFMA's sums already hold the weight
    scales but for the row's base, and a block's product takes one factor, its
    activation code's 2^(sx - 127), which a lane's 4 rows and both tiles share.
    The bases' 2^(base - 121) scale each row once, at the end."""
    lane = c["lane"]
    j = lane // 16
    slices = ug_slices(c)
    per = k // 32 // slices
    rounds = per // UG_ROUND_942
    s_row = lds_row(k // 32)
    # FOLD_T1 - 8 base in every byte: the tables at d = code - base
    t1s = [fx.Int32(FOLD_T1) - ba[t] * 0x08080808 for t in range(2)]
    # the high table's mantissa bits in a VGPR: one v_and_or_b32 a table
    mant = fresh(FOLD_MANT)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    ahead = min(UG_FOLD_AHEAD_942, rounds)
    wb, cb = lb
    ops = [
        (
            wops[r] if r < len(wops) else ug_weight_loads_942(c, w, wb, k, r),
            cops[r] if r < len(cops) else ug_fold_code_loads_942(c, ws, cb, k, r),
        )
        for r in range(ahead)
    ]
    for r in range_constexpr(rounds):
        if const_expr(r + ahead < rounds):
            ops.append(
                (
                    ug_weight_loads_942(c, w, wb, k, r + ahead),
                    ug_fold_code_loads_942(c, ws, cb, k, r + ahead),
                )
            )
        wds, cws = ops[r]
        accs = ug_round_fold_942(
            accs,
            wds,
            cws,
            t1s,
            mant,
            kb0 + UG_ROUND_942 * r,
            xl,
            xsl,
            col,
            xb,
            s_row,
            j,
        )
        # as in the exact path: the next round's conversions and MFMAs stay
        # below this round's pinned accumulators
        rocdl.sched_barrier(0)
    out = []
    for t in range_constexpr(2):
        for q in range_constexpr(4):
            # 2^(base - 121): the f32 exponent field base + 6
            g = byte_exp2(bq[t], q, 6)
            out.append(accs[t][q] * g)
    return fx.Vector.from_elements(out, fx.Float32)


def ug_round_fold_942(accs, wds, cws, t1s, mant, kr, xl, xsl, col, xb, s_row, j):
    """One round of the folded ug GEMV: UG_ROUND_942 K blocks from block kr
    for both tiles, the B operand (from dword pair xb + 4 kr of xl) and activation
    code (LDS row `col`) of a block read once from LDS for both. Returns the
    accumulators through `pin_acc`."""
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    for b4 in range_constexpr(UG_ROUND_942 // 4):
        sx4 = fx.Vector(
            fx.ptr_load(
                xsl + (col * s_row + kr + 4 * b4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for i in range_constexpr(4):
            b = 4 * b4 + i
            xv = fx.Vector(
                fx.ptr_load(
                    xl + 2 * (xb + (kr + b) * 4 + j),
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )
            )
            bx = pair_i64(xv[0], xv[1])
            # 2^(sx - 127): the activation block's scale
            f = (fx.Int32(sx4[i]) << 23).bitcast(fx.Float32)
            for t in range_constexpr(2):
                t0d, t1d = fold_tables(cws[t], b, t1s[t], mant)
                lo, hi = fp4x8_lut(wds[t][b], t0d, t1d)
                d = mfma_fp8(pair_i64(lo, hi), bx, zero)
                accs[t] = acc_scaled(accs[t], d, f)
    return accs


def ug_gemv_exact_942(c, w, ws, e, n_rows, k, rg0, kb0, xl, xsl, col, xb, wb):
    """The exact gfx942 ug GEMV, for a wave with a row half the fold cannot
    take: the FP4 values at d = 0 (`fp4x8_lut`, the value times 2^-6), the
    MFMA with a zero accumulator, then each of a lane's 4 rows times its own
    2^(code + sx - 248). `wb`: the weight loads' lane offsets
    (`ug_load_bases_942`)."""
    lane = c["lane"]
    j = lane // 16
    slices = ug_slices(c)
    per = k // 32 // slices
    rounds = per // UG_ROUND_942
    s_row = lds_row(k // 32)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    ahead = min(UG_EXACT_AHEAD_942, rounds)
    # shares nothing with the folded paths' lane math, which LLVM would
    # otherwise hoist above the branch and hold all at once (spills)
    wb = fresh(wb)
    sb = ug_code_base_942(c, e, n_rows, k, rg0, kb0)
    ops = [
        (ug_weight_loads_942(c, w, wb, k, r), ug_code_loads_942(c, ws, sb, k, r))
        for r in range(ahead)
    ]
    for r in range_constexpr(rounds):
        if const_expr(r + ahead < rounds):
            ops.append(
                (
                    ug_weight_loads_942(c, w, wb, k, r + ahead),
                    ug_code_loads_942(c, ws, sb, k, r + ahead),
                )
            )
        wds, scs = ops[r]
        accs = ug_round_fast(
            accs, wds, scs, kb0 + UG_ROUND_942 * r, xl, xsl, col, xb, s_row, j
        )
        # Without this barrier LLVM moves the next round's FP4 conversions and
        # MFMAs, which do not depend on the pinned accumulators, up into this
        # round. They read the next round's loads, so the wave then waits for
        # loads issued only one round earlier instead of UG_EXACT_AHEAD_942 rounds
        # earlier.
        rocdl.sched_barrier(0)
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def fp4_round_loads_942(c, w, ws, e, n_rows, k, rg0, kb0):
    """gfx942 ug: one round's loads (`UG_ROUND_942` K blocks from block kb0,
    a multiple of UG_ROUND_942) for tiles rg0 and rg0 + 1 of expert e's MXFP4
    weight: [experts * n_rows, k / 2] bytes (two e2m1 a byte, the lower K in
    the low nibble) in `weights942.fp4_tile_major` order, and e8m0 codes
    [experts * n_rows, k / 32] in `weights942.codes_tile_rounds` order. A
    lane (row lane % 16 of a tile, K chunk j = lane / 16) needs a dword a
    block, the 8 e2m1 of K 32 b + 8 j .. + 8, and gets the dwords of 4 blocks
    with one 16-byte load. The 64 lanes of such a load read 1 KB that is
    contiguous. A lane also loads the round's codes of rows 4 j .. 4 j + 3 of
    each tile, the rows of its accumulator values, which are 4 UG_ROUND_942
    contiguous bytes. Loads only, nothing waits on them here."""
    lane = c["lane"]
    j = lane // 16
    kd, kc = k // 8, k // 32
    per_row = UG_ROUND_942 // 4
    wds, scs = [], []
    for t in range_constexpr(2):
        tile_row = e * n_rows + (rg0 + t) * 16
        # A 64-byte step of the tile's 16 rows is 256 dwords, and the round
        # starts at step kb0 / 4.
        base = fresh(tile_row * kd + 4 * lane) + kb0 * 64
        steps = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(w),
                    base + 256 * m,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
            for m in range(UG_ROUND_942 // 4)
        ]
        wds.append([fx.Int32(steps[b // 4][b % 4]) for b in range(UG_ROUND_942)])
        # A round of the tile's codes is 16 rows x UG_ROUND_942 bytes, which is
        # 4 UG_ROUND_942 dwords, and lane group j's rows start UG_ROUND_942 j
        # dwords into it.
        sbase = fresh(tile_row * (kc // 4) + UG_ROUND_942 * j) + kb0 * 4
        words = []
        for h in range_constexpr(per_row):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(ws),
                    sbase + 4 * h,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
            words += [fx.Int32(v[i]) for i in range(4)]
        scs.append([words[q * per_row : (q + 1) * per_row] for q in range(4)])
    return wds, scs


def fp4_mfma_942(acc, wword, bx, codes, sxm):
    """One 32-wide K block of a gfx942 FP4 tile: the lane's e2m1 dword
    `wword` to FNUZ bytes (`fp4x8_fnuz`), the FP8 MFMA against the B
    operand `bx` with a zero accumulator, then each of the lane's 4 values
    (rows 4 (lane / 16) + q) added times 2^(code_q + 7 + sx - 254): `codes`
    the rows' e8m0 codes of the block, `sxm` the activation code minus
    120. The + 7 undoes the 2^-7 of the FP4 to FNUZ conversion."""
    even, odd = fp4x8_fnuz(wword)
    d = mfma_fp8(pair_i64(even, odd), bx, fx.Vector.filled(4, 0.0, fx.Float32))
    vals = []
    for q in range_constexpr(4):
        f = ((codes[q] + sxm) << 23).bitcast(fx.Float32)
        vals.append(fx.Float32(fmath.fma(d[q], f, acc[q])))
    return fx.Vector.from_elements(vals, fx.Float32)


def fp4_mfma_fast(acc, wword, bx, fcs, sf):
    """One 32-wide K block of a gfx942 FP4 tile: the lane's e2m1 dword
    `wword` to FNUZ bytes (`fp4x8_fnuz`), the FP8 MFMA against the B
    operand `bx` with a zero accumulator, then each of the lane's 4 values
    (rows 4 (lane / 16) + q) added times 2^(code_q + 7 + sx - 254), as two
    factors: times `sf` = 2^(sx - 120) (MIDS, `ug_mid_store_942`), then
    the FMA by `fcs[q]` = 2^(code_q - 127) (`code_f32`, the rows' e8m0
    codes of the block). The + 7 undoes the 2^-7 of the FP4 to FNUZ
    conversion. The first product is exact, so the FMA rounds the same
    value d 2^(code_q + sx - 247) as one factor would: d is 0 or a multiple
    of 2^-18 (FNUZ bytes of an e2m1 value, multiples of 2^-8, times MID
    bytes, of 2^-10) below 2^9 in magnitude (32 products of at most
    6 2^-7 and 224), and sx is in [86, 126] (`code_ceil` of an amax of at
    least 1e-10 and at most LIMIT^2 over FP8_MAX): d sf is a normal f32.
    One scaling of the lane's 4 values (two packed multiplies) where a
    factor of each would take an add."""
    even, odd = fp4x8_fnuz(wword)
    d = mfma_fp8(pair_i64(even, odd), bx, fx.Vector.filled(4, 0.0, fx.Float32))
    vals = []
    for q in range_constexpr(4):
        vals.append(fx.Float32(fmath.fma(d[q] * sf, fcs[q], acc[q])))
    return fx.Vector.from_elements(vals, fx.Float32)


def code_f32(words, i):
    """2^(c - 127) as f32 for the e8m0 code c in byte i of a list of dwords:
    its f32 bits c << 23, one SDWA shift that reads the byte (shift and
    mask apart, LLVM's ops, take two)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Int32(words[i // 4]).ir_value()],
            "v_lshlrev_b32_sdwa $0, 23, $1 dst_sel:DWORD dst_unused:UNUSED_PAD"
            f" src0_sel:DWORD src1_sel:BYTE_{i % 4}",
            "=v,v",
        )
    )


def code_byte(words, i):
    """Byte i of a list of dwords, as an Int32."""
    return (words[i // 4] >> (8 * (i % 4))) & 0xFF


@traced
def gemv_fp4_pair_942(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, col):
    """gfx942 `gemv_fp4_pair`: tiles rg0 and rg0 + 1 of expert e's MXFP4
    weight against up to TILE MXFP8 rows in LDS over this wave's K slice
    `ks` -> both tiles' partial C, a Vector of 8 (tile t's rows
    4 (lane / 16) + q, column lane % 16, whose LDS row is `col`). The
    activations hold each 8-value chunk even K first (`put_mxfp8_group`).
    A block's B operand and code, read once from LDS, feed both tiles' MFMAs."""
    lane = c["lane"]
    j = lane // 16
    slices = c["rs"].ug_k_slices
    per = k // 32 // slices
    assert per % UG_ROUND_942 == 0, (k, slices)
    rounds = per // UG_ROUND_942
    kb0 = ks * per
    x_row, s_row = lds_row(k // 4), lds_row(k // 32)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    ops = [
        fp4_round_loads_942(c, w, ws, e, n_rows, k, rg0, kb0 + UG_ROUND_942 * r)
        for r in range(min(UG_AHEAD_942, rounds))
    ]
    for r in range_constexpr(rounds):
        if const_expr(r + UG_AHEAD_942 < rounds):
            ops.append(
                fp4_round_loads_942(
                    c, w, ws, e, n_rows, k, rg0, kb0 + UG_ROUND_942 * (r + UG_AHEAD_942)
                )
            )
        wds, scs = ops[r]
        accs = ug_round_942(
            accs, wds, scs, kb0 + UG_ROUND_942 * r, xl, xsl, col, x_row, s_row, j
        )
        # Without this barrier LLVM moves the next round's FP4 conversions and
        # MFMAs, which do not depend on the pinned accumulators, up into this
        # round. They read the next round's loads, so the wave then waits for
        # loads issued only one round earlier instead of UG_AHEAD_942 rounds
        # earlier.
        rocdl.sched_barrier(0)
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def code_byte_fast(words, i):
    """Byte i of a list of dwords, as an Int32: one VALU op each (byte 1's
    shift and mask, two ops as LLVM picks them, one v_bfe_u32 here)."""
    w = words[i // 4]
    if const_expr(i % 4 == 1):
        return fx.Int32(
            llvm.inline_asm(
                T.i32, [fx.Int32(w).ir_value()], "v_bfe_u32 $0, $1, 8, 8", "=v,v"
            )
        )
    return (w >> (8 * (i % 4))) & 0xFF


def ug_round_942(accs, wds, scs, kr, xl, xsl, col, x_row, s_row, j):
    """One round of the gfx942 ug GEMV: UG_ROUND_942 K blocks from block kr
    (an int or a traced Int32) for both tiles, the B operand and activation
    code of a block read once from LDS for both. Returns the accumulators
    through `pin_acc`."""
    for b4 in range_constexpr(UG_ROUND_942 // 4):
        sx4 = fx.Vector(
            fx.ptr_load(
                xsl + (col * s_row + kr + 4 * b4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for i in range_constexpr(4):
            b = 4 * b4 + i
            xv = fx.Vector(
                fx.ptr_load(
                    xl + (col * x_row + (kr + b) * 8 + 2 * j),
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )
            )
            bx = pair_i64(xv[0], xv[1])
            sxm = sx4[i] - 120
            for t in range_constexpr(2):
                codes = [code_byte(scs[t][q], b) for q in range(4)]
                accs[t] = fp4_mfma_942(accs[t], wds[t][b], bx, codes, sxm)
    return [pin_acc(a) for a in accs]


def ug_round_fast(accs, wds, scs, kr, xl, xsl, col, xb, s_row, j):
    """One round of the exact gfx942 ug GEMV: UG_ROUND_942 K blocks from
    block kr (an int or a traced Int32) for both tiles, the B operand and
    activation code of a block read once from LDS for both. Returns the
    accumulators through `pin_acc`."""
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    for b4 in range_constexpr(UG_ROUND_942 // 4):
        sx4 = fx.Vector(
            fx.ptr_load(
                xsl + (col * s_row + kr + 4 * b4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for i in range_constexpr(4):
            b = 4 * b4 + i
            xv = fx.Vector(
                fx.ptr_load(
                    xl + 2 * (xb + (kr + b) * 4 + j),
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )
            )
            bx = pair_i64(xv[0], xv[1])
            # the FP4 values times 2^-6: 2^(code + 6 + sx - 254)
            sxm = sx4[i] - 121
            for t in range_constexpr(2):
                lo, hi = fp4x8_lut(wds[t][b], FOLD_T0, FOLD_T1)
                d = mfma_fp8(pair_i64(lo, hi), bx, zero)
                vals = []
                for q in range_constexpr(4):
                    f = ((code_byte_fast(scs[t][q], b) + sxm) << 23).bitcast(fx.Float32)
                    vals.append(fx.Float32(fmath.fma(d[q], f, accs[t][q])))
                accs[t] = fx.Vector.from_elements(vals, fx.Float32)
    return [pin_acc(a) for a in accs]


def ug_gate_up_942(red, rs, p, half, r, t):
    """gfx942 ug epilogue: the gate and up sums of intermediate column 16 half
    + r of group p for pick t. The gfx942 w13 copy (`weights942.moe_copies`)
    interleaves gate and up a row (row 2 i the gate of column i, row 2 i + 1
    its up), so a wave's two 16-row tiles hold columns 16 half .. + 7 (tile 0)
    and + 8 .. + 15 (tile 1), the gate in an even row and the up in the next."""
    tile = r // 8
    rg = 2 * (r % 8)
    out = []
    for row in (rg, rg + 1):
        at = (16 * (row // 4) + t) * 4 + row % 4
        out.append(
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, half, ks, tile) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
        )
    return out


def mid_word_942(d, row, part, i):
    """gfx942 MID word of a pick row: intermediate columns 32 part + i (i % 8
    in 0, 1: the chunk's even, then odd values). Within each 128-column step
    a lane group's four 8-byte chunks lie together (`mid_operands_942`):
    chunk (block part % 4, j = i / 8) at bytes 32 j + 8 (part % 4)."""
    return row * d.mid_words + part // 4 * 32 + 8 * (i // 8) + 2 * (part % 4) + i % 8


@traced
def ug_mid_store_942(c, d, q8, code, part, i, row, live):
    """gfx942 ug epilogue: thread i's FP8 value `q8` of group `part` into
    MID, 4 threads a word: values i, i + 2, i + 4, i + 6 of an 8-value chunk
    (`mid_word_942`), and the group's code into MIDS (`[pick row][inter / 32]`
    i32; TP8: its scale 2^(code - 120) as f32, `fp4_mfma_fast`)."""
    lane = c["lane"]
    nb = [
        lane_gather(q8.bitcast(fx.Int32), fx.min(lane + 2 * q, 63)).bitcast(fx.Float32)
        for q in range(1, 4)
    ]
    word = fp8_pack4(q8, *nb)
    if const_expr(c["rs"].fast):
        code = (code + 7) << 23
    if (i % 8 < 2) & live:
        st_dev(word, c["mid"], mid_word_942(d, row, part, i))
    if (i == 0) & live:
        st_dev(code, c["mids"], row * (d.inter // 32) + part)


# ---------------------------------------------------------------- gfx942 spread ug
def spread_plan(c, nu):
    """The spread ug's columns of a step of |U| = `nu` (`RouteShape.spread`):
    (the columns, the columns the workers run whole -- a worker one, while
    there are as many --, the split rounds of the columns past them:
    `UG_SK_ROUNDS` an item)."""
    rs = c["rs"]
    cols = nu * rs.ug_cols
    whole = fx.min(cols, fx.Int32(rs.ug_workers))
    return cols, whole, (cols - whole) * (UG_ITEMS * UG_SK_ROUNDS)


def ug_item_slot(j, t):
    """RED's 64-lane slot of item j (`UG_ITEMS`) of a spread ug column, tile
    t of its half: `ug_red_slot` of a one-group pass over `UG_QUARTERS` K
    slices."""
    return (umod(j, 2) * UG_QUARTERS + udiv(j, 2)) * 2 + t


def ug_col_args(c, col, j):
    """Spread ug column `col` (slot col / ug_cols of U, FP4 group
    col % ug_cols), its 16-column half j % 2: (the slot's expert, its first
    w13 tile 4 g + 2 (j % 2), the LDS row of the lane's pick)."""
    s, lane, tab = c["S"], c["lane"], c["tab"]
    rs = c["rs"]
    u = udiv(col, rs.ug_cols)
    g = col - u * rs.ug_cols
    e = rs.union_expert(tab, s, u)
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    pick = rs.pick_at(tab, first + fx.min(umod(lane, 16), count - 1))
    return e, 4 * g + 2 * umod(j, 2), udiv(pick, rs.topk)


def ug_col_live(c, col):
    """Whether the lane's MFMA column (lane % 16) is a pick of spread ug
    column `col`'s slot: the columns past its picks repeat the last
    (`ug_col_args`), and nothing reads their sums."""
    rs, tab = c["rs"], c["tab"]
    u = udiv(col, rs.ug_cols)
    first = rs.slot_first(tab, u)
    return umod(c["lane"], 16) < rs.slot_first(tab, u + 1) - first


def ug_zero_b(c):
    """The spread ug's zero B operand words (`stage_lds`' "ugz", `UGZ_WORDS`),
    which every wave of a worker zeroes ahead of its GEMVs: all write zeros,
    so no barrier, and a wave's own LDS accesses run in order. A lane whose
    MFMA column no pick reads (`ug_col_live`) reads its B operand there
    instead of the last pick's row (`gemv_fp4_pair_fast`): the same sums in
    the picks' columns, and MFMAs whose other columns (15 in a slot of one
    pick) multiply zeros, which takes less power: the ug's compute runs with
    the clock throttled."""
    lane, z = c["lane"], c["ugz"]
    assert UGZ_WORDS == 5 * 64, UGZ_WORDS
    fx.ptr_store(fx.Vector.filled(4, 0, fx.Int32), z + lane * 4)
    fx.ptr_store(fx.Int32(0), z + (4 * 64 + lane))


def ug_col_gemv(c, col, j, ks, slices, pro=None):
    """`ug_col_args`' tiles over K slice `ks` of `slices` against the slot's
    picks (`gemv_fp4_pair_fast`, `pro` its prologue) -> the wave's partial C,
    a Vector of 8. The columns past the picks read the zero words
    (`ug_zero_b`)."""
    d, a = c["d"], c["args"]
    e, rg0, xcol = ug_col_args(c, col, j)
    offs = stage_lds(c["S"], c["rs"])["offsets"]
    return gemv_fp4_pair_fast(
        dict(
            c,
            ug_slices=slices,
            fold_pro=True,
            ug_live=ug_col_live(c, col),
            # the zero words from the x tile (c["xl"], `run_moe`)
            ugz_off=offs["ugz"] - offs["x8rl"],
        ),
        a["w13"],
        a["w13_s"],
        e,
        2 * d.inter_real,
        HIDDEN,
        rg0,
        ks,
        c["xl"],
        c["xsl"],
        xcol,
        pro,
    )


def ug_item_prologue(c, col, j):
    """Item j of spread ug column `col`: its `gemv_942_prologue` (its first
    `UG_PRO_AHEAD_942` rounds), after the wave's `ug_zero_b`, which its GEMVs
    read."""
    d, a = c["d"], c["args"]
    ug_zero_b(c)
    e, rg0, _ = ug_col_args(c, col, j)
    return gemv_942_prologue(
        dict(c, ug_slices=UG_QUARTERS),
        a["w13"],
        a["w13_s"],
        e,
        2 * d.inter_real,
        HIDDEN,
        rg0,
        udiv(j, 2),
        UG_PRO_AHEAD_942,
    )[:3]


@traced
def ug_item_gemv(c, col, j, pro):
    """Item j of spread ug column `col`: its half j % 2 over K quarter j / 2
    (`ug_col_gemv`; `pro`: its `ug_item_prologue`, issued already)."""
    return ug_col_gemv(c, col, j, udiv(j, 2), UG_QUARTERS, pro)


@traced
def ug_round_gemv(c, col, j, r):
    """Round r of item j of split column `col`: the item's half over K slice
    r of its quarter, a `UG_SK_SLICES` slice (`ug_col_gemv`)."""
    return ug_col_gemv(c, col, j, udiv(j, 2) * UG_SK_ROUNDS + r, UG_SK_SLICES)


def ug_item_red(c, j, acc):
    """A wave's partial C of item j into its RED slots."""
    lane, red = c["lane"], c["red"]
    for t in range_constexpr(2):
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (ug_item_slot(j, t) * 64 + lane) * 4,
        )


def ugp_pair(t, i, j):
    """UGP's first pair of a split round's tile t values of the lane of
    column i (lane % 16, a pick of the slot: < TILE) and K chunk j (lane /
    16): a tile's live lanes together, the columns' in order, 4 pairs a
    lane (`UGP_PAIRS` a round)."""
    return (t * TILE * 4 + i * 4 + j) * 4


@traced
def ug_item_put(c, item, acc, live):
    """A wave's partial C of split round `item` to UGP: the values of the
    lanes whose column is a pick of the slot (`live`, `ug_col_live`; nothing
    reads the others' sums), as mailbox pairs at device scope. The fixer
    polls the very pairs (`ug_items_spin`): no store drain, so the wave's own
    item goes on at once, and no flag."""
    lane = c["lane"]
    at = item * UGP_PAIRS + ugp_pair(0, lane % 16, lane // 16)
    if live:
        for t in range_constexpr(2):
            for h in range_constexpr(2):
                c["put_words"](
                    c["ugp"],
                    at + (t * TILE * 4 * 4 + 2 * h),
                    [acc[4 * t + 2 * h + e].bitcast(fx.Int32) for e in range(2)],
                )


def ug_items_pairs(c, x, col):
    """The UGP pairs a lane of a fixer reads of split column x (spread ug
    column `col`), wave j item j: its `UG_SK_ROUNDS` rounds' partials
    (`ug_item_put`) of one tile, two pairs a load, round-major. Lane i + 16 k
    (k the K chunk) holds tile i / 8's values of pick i % 8 (a tile's picks
    are `TILE` <= 8): half the loads of both tiles a lane. A lane whose pick
    is none of the slot's reads the last pick's (its sums unread)."""
    wave, lane = c["wave"], c["lane"]
    rs, tab = c["rs"], c["tab"]
    assert TILE <= 8
    u = udiv(col, rs.ug_cols)
    count = rs.slot_first(tab, u + 1) - rs.slot_first(tab, u)
    i = lane % 16
    at = ugp_pair(i // 8, fx.min(i % 8, count - 1), lane // 16)
    unit0 = (x * UG_ITEMS + wave) * UG_SK_ROUNDS
    return [
        at + ((unit0 + r) * UGP_PAIRS + 2 * h)
        for r in range(UG_SK_ROUNDS)
        for h in range(2)
    ]


# A fixer's loads of a split column (`ug_items_issue`): a 16-byte load each.
UG_ITEMS_LOADS = UG_SK_ROUNDS * 2
UG_ITEMS_WORDS = UG_ITEMS_LOADS * 4


def ug_items_issue(c, x, col):
    """`ug_items_pairs`' loads of split column x, at device scope: their
    words (value, tag, value, tag a load). Loads only: a fixer's columns go
    out together (`stage_ug_spread`)."""
    words = []
    pairs = ug_items_pairs(c, x, col)
    assert len(pairs) == UG_ITEMS_LOADS
    for i in pairs:
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["ugp"].value),
                fx.Int32(i) * 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        words += [v[e] for e in range(4)]
    return words


@traced
def ug_items_spin(c, issue):
    """The words of `issue` (a fixer's columns' `ug_items_issue`), all
    re-loaded while any pair's tag is not this launch's (as
    `Mailbox.poll`): one round trip for every column once they landed."""
    tag = c["mb_tag"]
    v = issue()
    nw = len(v)
    v = fx.Vector.from_elements(v, fx.Int32)

    def stale(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    while stale(v):
        rocdl.s_sleep(1)
        v = fx.Vector.from_elements(issue(), fx.Int32)
    return v


@traced
def ug_items_spin_from(c, v, issue):
    """`ug_items_spin` of words `v` issued ahead."""
    tag = c["mb_tag"]
    nw = v.type.shape[0]

    def stale(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    while stale(v):
        rocdl.s_sleep(1)
        v = fx.Vector.from_elements(issue(), fx.Int32)
    return v


def ug_items_red(c, v, off):
    """A fixer wave's item from its polled words `v` (`ug_items_spin`), the
    column's from word `off`: its tile's rounds' partials summed in round
    order into RED, at the lane of its pick (`ug_items_pairs`)."""
    wave, lane, red = c["wave"], c["lane"], c["red"]
    i = lane % 16
    vs = []
    for r in range_constexpr(UG_SK_ROUNDS):
        e0 = off + r * 8
        vs.append(
            fx.Vector.from_elements(
                [fx.Int32(v[e0 + 2 * q]).bitcast(fx.Float32) for q in range(4)],
                fx.Float32,
            )
        )
    acc = vs[0]
    for r in range_constexpr(1, UG_SK_ROUNDS):
        acc = acc + vs[r]
    fx.ptr_store(
        acc, red + (ug_item_slot(wave, i // 8) * 64 + i % 8 + 16 * (lane // 16)) * 4
    )


def ug_col_gate_up_942(red, half, r, t):
    """`ug_gate_up_942` of a spread ug column: the gate and up sums of its
    column 16 half + r for pick t, the K quarters summed pairwise in order."""
    tile = r // 8
    rg = 2 * (r % 8)
    out = []
    for row in (rg, rg + 1):
        at = (16 * (row // 4) + t) * 4 + row % 4
        out.append(
            pairwise_sum(
                [
                    fx.ptr_load(
                        red + ((half * UG_QUARTERS + kq) * 2 + tile) * 64 * 4 + at
                    )
                    for kq in range(UG_QUARTERS)
                ]
            )
        )
    return out


@traced
def ug_col_epilogue(c, col):
    """Spread ug column `col`'s epilogue from RED (`ug_epilogue` of one FP4
    group), a thread a (pick j, column i): silu x up, bf16, the MXFP8 requant
    -> MID / MIDS (the slot's pick rows)."""
    tid, tab = c["tid"], c["tab"]
    red, d, rs = c["red"], c["d"], c["rs"]
    u = udiv(col, rs.ug_cols)
    g = col - u * rs.ug_cols
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    if tid < rs.tile_picks * UG_PART:
        t = udiv(tid, UG_PART)
        i = umod(tid, UG_PART)
        half = udiv(i, 16)
        r = umod(i, 16)
        gv, up = ug_col_gate_up_942(red, half, r, t)
        gc = fx.min(gv, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        ug_mid_store_942(c, d, q8, code, g, i, first + t, t < count)


def spread_fixer_cols(rs):
    """A fixer's split columns at most (`stage_ug_spread`): the columns past
    the workers', over the shared units' CTAs."""
    nf = rs.ctas - rs.ug_workers
    assert nf == rs.shared_units
    return -(-max(0, rs.max_u * rs.ug_cols - rs.ug_workers) // nf)


@traced
def stage_ug_spread(c, bid, mark, ug_in_point):
    """gfx942, one token tile (`RouteShape.spread`): the ug's columns spread
    over the launch's CTAs. A worker (every CTA but the shared units', from
    the one past them) runs a column of its own -- wave j its item j (`UG_ITEMS`),
    the K quarters summed in order in RED, its epilogue, its flag -- while
    there are as many, and first, the columns past the workers' being split
    into their items' rounds (`UG_SK_ROUNDS` an item) over all of them, its
    share of those: a wave a round (a wave an item left the item's 4 more
    rounds on one wave, past every other wave's end), its partial C to UGP and
    its flag (`ug_item_put`). The shared units' CTAs, once their unit is done,
    fix the split columns up: an item's rounds polled and summed in order
    into RED, the column's epilogue, its flag. A column's flag is UGF (slot,
    group): `RouteShape.ugf_parts` a slot."""
    s, tid, wave = c["S"], c["tid"], c["wave"]
    rs, tab = c["rs"], c["tab"]
    n = rs.ug_workers
    nf = rs.ctas - n
    # (the split columns: fewer than the workers)
    assert rs.max_u * rs.ug_cols < 2 * n
    # read here: a method call on `c` inside the traced branches below would
    # make it one of their results
    ug_mark = c.get("ug_mark")
    w = (bid - rs.ug0 % rs.ctas + rs.ctas) % rs.ctas
    # the down stage's first loads (`down_first_flat`): a worker's past its
    # column's flag (its drain waits on every load before it), a fixer's
    # ahead of its fix-ups, whose round trips they share: its down starts
    # past them without one of its own
    rounds, xt = down_plan_942(rs)
    assert rounds > 0 and len(token_tiles(s)) == 1
    early = fx.Vector.filled(down_first_words(c, bid), 0, fx.Int32)
    if w < n:
        # X8R (ready long before the routing) first: after the routing lands
        # only its own poll remains
        load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s)
        load_route(c, tab)
        if const_expr(mark is not None):
            mark(ug_in_point)
            mark(ug_in_point + 3, core_clock=True)
        _, whole, units = spread_plan(c, c["rs"].n_union(tab, s))
        u0 = udiv(w * units, n)
        n_sk = udiv((w + 1) * units, n) - u0
        # this wave's split rounds first (rounds wave, wave + WAVES, .. of
        # the worker's share: one at most from 286 workers), their partials
        # out early for the fixers; then its item of the worker's own column
        per_col = UG_ITEMS * UG_SK_ROUNDS
        # the own item's first loads out ahead of the split rounds, whose
        # round trip they share (a worker past the columns loads the last
        # one's, unused)
        pro = ug_item_prologue(c, fx.min(w, whole - 1), wave)
        rocdl.sched_barrier(0)
        for q in range(wave, n_sk, WAVES):
            unit = u0 + q
            x = udiv(unit, per_col)
            rem = unit - x * per_col
            # the round's item (< UG_ITEMS) and K slice (< UG_SK_ROUNDS),
            # masked to their range: LLVM then knows them small, and their
            # multiply-adds take no 64-bit addend whose undefined high half
            # can be the own item's in-flight loads' (a wait on them first)
            j = udiv(rem, UG_SK_ROUNDS) & (UG_ITEMS - 1)
            acc = ug_round_gemv(c, whole + x, j, (rem - j * UG_SK_ROUNDS) & 7)
            ug_item_put(c, unit, acc, ug_col_live(c, whole + x))
        if w < whole:
            acc = ug_item_gemv(c, w, wave, pro)
            ug_item_red(c, wave, acc)
        if const_expr(ug_mark is not None):
            ug_mark(0)
        gpu.barrier()
        if const_expr(ug_mark is not None):
            ug_mark(1)
        if w < whole:
            ug_col_epilogue(c, w)
            publish(c["put"], c["ugf"], w, 1, tid == 0)
        early = down_first_flat(c, bid)
    else:
        load_route(c, tab)
        cols, whole, _ = spread_plan(c, c["rs"].n_union(tab, s))
        early = down_first_flat(c, bid)
        # the even shared units' CTAs first: an odd unit waits on its even
        # partner's (`smid_quant`), so it reaches here later
        f = w - n
        rank = f // 2 + (f % 2) * ((nf + 1) // 2)
        nsplit = cols - whole
        # its columns rank, rank + nf, .. (unrolled): every column's
        # partials polled at once (not a round trip each in series under
        # the workers' streams), their epilogues in turn, then one drain for
        # all and their flags. A
        # column past the split ones re-reads the first's (no epilogue)
        per_fixer = spread_fixer_cols(rs)
        xs = [rank + k * nf for k in range(per_fixer)]
        if const_expr(per_fixer > 0):  # noqa: SIM102 (a build-time and a run-time test)
            if rank < nsplit:
                xk = [rank] + [
                    (xs[k] < nsplit).select(xs[k], rank) for k in range(1, per_fixer)
                ]
                # two columns' polls at once; a third's once the first is
                # summed (its words' registers free: the down stage's first
                # loads are in flight too)
                head = min(per_fixer, 2)

                def issue():
                    words = []
                    for k in range_constexpr(head):
                        words += ug_items_issue(c, xk[k], whole + xk[k])
                    return words

                def issue_tail():
                    return ug_items_issue(c, xk[head], whole + xk[head])

                v = ug_items_spin(c, issue)
                v2 = fx.Vector.filled(UG_ITEMS_WORDS, 0, fx.Int32)
                for k in range_constexpr(per_fixer):
                    if xs[k] < nsplit:
                        if const_expr(k < head):
                            ug_items_red(c, v, k * UG_ITEMS_WORDS)
                            if const_expr(k == 0 and per_fixer > head):  # noqa: SIM102
                                if xs[head] < nsplit:
                                    v2 = fx.Vector.from_elements(issue_tail(), fx.Int32)
                        else:
                            assert k == head and per_fixer == head + 1
                            ug_items_red(c, ug_items_spin_from(c, v2, issue_tail), 0)
                        gpu.barrier()
                        ug_col_epilogue(c, whole + xs[k])
                        # RED read: the next column's sums overwrite it
                        gpu.barrier()
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                for k in range_constexpr(per_fixer):
                    if (xs[k] < nsplit) & (tid == k * 64):
                        c["put"](c["ugf"], whole + xs[k], 1)
    gpu.barrier()
    return early


def mul_u24(x, k, y=None):
    """X k (+ y): 0 <= x < 2^24, 0 < k < 2^24 a constant, the result below
    2^31 (the caller's ranges). One full-rate v_mul_u32_u24 / v_mad_u32_u24
    where a traced multiply is a quarter-rate v_mul_lo_u32 / v_mad_u64_u32
    (the gfx942 down's lane math: a round's VALU time)."""
    assert 0 < k < (1 << 24)
    if const_expr(y is None):
        return fx.Int32(
            llvm.inline_asm(
                T.i32,
                [fx.Int32(x).ir_value(), fx.Int32(k).ir_value()],
                "v_mul_u32_u24 $0, $2, $1",
                "=v,v,s",
            )
        )
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(x).ir_value(), fx.Int32(k).ir_value(), fx.Int32(y).ir_value()],
            "v_mad_u32_u24 $0, $1, $2, $3",
            "=v,v,s,v",
        )
    )


def small_udiv(x, d, bound):
    """X // d for 0 <= x < bound (a constant d > 0): a multiply-shift
    (`mul_u24`), exact over the whole range (checked here), for a traced
    `//`'s signed division and its fix-ups."""
    for sh in range(1, 31):
        m = -(-(1 << sh) // d)
        if m >= (1 << 24) or (bound - 1) * m >= (1 << 31):
            break
        if all((v * m) >> sh == v // d for v in range(bound)):
            return mul_u24(x, m) >> sh
    raise AssertionError(("small_udiv", d, bound))


def pick_w_942(c, tab, p):
    """`RouteShape.pick_w` of pick p (t topk + k) in the gfx942 down: the
    same route table word, (t topk + k) - t topk past t 2 topk + topk, its
    address by `small_udiv` and `mul_u24`."""
    rs = c["rs"]
    t = small_udiv(p, rs.topk, rs.picks)
    return fx.ptr_load(tab + (mul_u24(t, rs.topk, p) + rs.topk)).bitcast(fx.Float32)


def down_fc_words(d) -> int:
    """`down_fc_store`'s words a wave: a down tile's 16 rows of e8m0 codes,
    inter_real / 32 a row, as f32 factors."""
    return 16 * (d.inter_real // 32)


def down_fc_addrs(c):
    """The wave's FCL words (`down_fc_store`) a lane writes and reads, once
    ahead of the down rounds (`stage_down_fast`): `fc_put` the 4 words of
    the lane's 4 codes (bytes 4 lane .. + 3 of the tile's, a lane past them
    the last again: row (byte / kc), block (byte % kc)), `fc_get` its rows
    4 (lane / 16) .. + 3 of block 0."""
    d, lane = c["d"], c["lane"]
    kc = d.inter_real // 32
    fcl = c["fcl"] + c["wave"] * down_fc_words(d)
    at = 4 * fx.min(lane, 4 * kc - 1)
    return {
        "fc_put": [fcl + (umod(at + i, kc) * 16 + udiv(at + i, kc)) for i in range(4)],
        "fc_get": fcl + 4 * udiv(lane, 16),
    }


def down_fc_store(c, w):
    """gfx942 down: the unit's e8m0 codes (`down_weights_fast`: dword `w` of
    the tile's 16 rows of inter_real / 32 bytes, a dword a lane) into the
    wave's words of FCL as f32 factors 2^(c - 127) (`code_f32`), K
    block-major (`[block][16 rows]`, `down_fc_addrs`): a lane's 4 rows of a
    block one 16-byte read (`down_mfma_fast`). Each code once where a lane's
    4 rows of each K block took 4 expansions a lane. The wave's LDS accesses
    run in order: the last unit's reads come before these stores, and its
    reads after them."""
    for i in range_constexpr(4):
        fx.ptr_store(code_f32([w], i).bitcast(fx.Int32), c["fc_put"][i])


def down_weights_942(c, e, task):
    """gfx942 down: rows 16 task .. of expert e's w2 ([experts * 5120,
    inter_real / 2] bytes in `weights942.fp4_tile_major` order, e8m0 codes
    [experts * 5120, inter_real / 32] row-major): a dword of 8 e2m1 a K block
    a lane (row lane % 16, K chunk lane / 16), 4 blocks a 16-byte load (the
    64 lanes 1 contiguous KB) and the last 2 blocks with one 8-byte load (512
    contiguous bytes), and the codes of rows 4 (lane / 16) .. + 3, 4 rows x
    inter_real / 32 contiguous bytes. Loads only."""
    lane, a, d = c["lane"], c["args"], c["d"]
    j = lane // 16
    kd, kc = d.inter_real // 8, d.inter_real // 32
    # The last step of a row is two K blocks at TP4, one at TP8.
    assert kc % 4 in (0, 1, 2), kc
    # The tile's 16 rows are 16 kd dwords, a 64-byte step of them 256 dwords.
    tile0 = (e * HIDDEN + task * 16) * kd
    base = fresh(tile0 + 4 * lane)
    wd = []
    for m in range_constexpr(kc // 4):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(a["w2"]),
                base + 256 * m,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        wd += [fx.Int32(v[i]) for i in range(4)]
    if const_expr(kc % 4 == 2):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(a["w2"]),
                fresh(tile0 + 2 * lane) + 256 * (kc // 4),
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        wd += [fx.Int32(v[i]) for i in range(2)]
    if const_expr(kc % 4 == 1):
        # TP8: one dword a lane.
        wd.append(
            fx.Int32(
                bo.buffer_load(
                    rsrc(a["w2"]),
                    fresh(tile0 + lane) + 256 * (kc // 4),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
        )
    # 4 rows' codes: 4 kc bytes from a multiple of 4 kc, so whole dwords.
    sw0 = (e * HIDDEN + task * 16 + 4 * j) * kc // 4
    nwords = kc
    sc = []
    for w0 in range_constexpr(0, nwords, 4):
        n = min(4, nwords - w0)
        v = bo.buffer_load(
            rsrc(a["w2_s"]), sw0 + w0, vec_width=n, dtype=T.i32, cache_modifier=CM_NT
        )
        if const_expr(n == 1):
            sc.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sc += [fx.Int32(v[q]) for q in range(n)]
    return wd, sc


def down_weights_fast(c, e, task):
    """gfx942 down: rows 16 task .. of expert e's w2 ([experts * 5120,
    inter_real / 2] bytes in `weights942.fp4_tile_major` order, e8m0 codes
    [experts * 5120, inter_real / 32] row-major): a dword of 8 e2m1 a K block
    a lane (row lane % 16, K chunk lane / 16), 4 blocks a 16-byte load (the
    64 lanes 1 contiguous KB) and the last block with one 4-byte load, and
    the tile's 16 x inter_real / 32 codes, a dword a lane (`down_fc_store`).
    Loads only."""
    lane, a, d = c["lane"], c["args"], c["d"]
    kd, kc = d.inter_real // 8, d.inter_real // 32
    # TP8: the last step of a row is one K block, and a tile's codes are a
    # dword a lane
    assert kc % 4 == 1 and 4 * kc <= 64, kc
    # The tile's 16 rows are 16 kd dwords, a 64-byte step of them 256 dwords.
    # 24-bit products (`mul_u24`): the rows below 2^24, their dwords 2^31
    rows = c["rs"].experts * HIDDEN + DOWN_TASKS * 16
    assert rows < (1 << 24) and rows * kd < (1 << 31)
    eh = mul_u24(e, HIDDEN)
    tile0 = mul_u24(eh + task * 16, kd)
    base = fresh(tile0 + 4 * lane)
    wd = []
    for m in range_constexpr(kc // 4):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(a["w2"]),
                base + 256 * m,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        wd += [fx.Int32(v[i]) for i in range(4)]
    wd.append(
        fx.Int32(
            bo.buffer_load(
                rsrc(a["w2"]),
                fresh(tile0 + lane) + 256 * (kc // 4),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
    )
    # the tile's 16 kc codes, a dword a lane (a lane past them the last):
    # `down_fc_store` expands them into LDS. A multiple of 16 kc bytes, not
    # negative: a shift, where a traced // is a signed floor division with its
    # fix-ups
    sw = udiv((eh + task * 16) * kc, 4) + fx.min(lane, 4 * kc - 1)
    v = bo.buffer_load(
        rsrc(a["w2_s"]), sw, vec_width=1, dtype=T.i32, cache_modifier=CM_NT
    )
    return wd, [fx.Int32(v)]


def mid_operands_942(c, first, count):
    """gfx942 down: the B operands of picks first .. first + min(count, 16)
    (column lane % 16 the pick, past them the last) from MID at device scope:
    8 bytes a K block (`mid_word_942`: a lane group's chunks of a step
    together, two 16-byte loads a step), and the pick's codes (MIDS)."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    kc = d.inter_real // 32
    row = first + fx.min(lane % 16, count - 1)
    lane_word = fresh(row * d.mid_words + 8 * j)
    bvs = []
    for st in range_constexpr(-(-kc // 4)):
        for h in range_constexpr(2):
            if const_expr(4 * st + 2 * h < kc):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c["mid"].value),
                        lane_word + (st * 32 + 4 * h),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                bvs.append(pair_i64(v[0], v[1]))
                if const_expr(4 * st + 2 * h + 1 < kc):
                    bvs.append(pair_i64(v[2], v[3]))
    base = row * (d.inter // 32)
    sxs = []
    for w0 in range_constexpr(0, kc, 4):
        n = min(4, kc - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sxs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sxs += [fx.Int32(v[q]) for q in range(n)]
    return bvs, sxs


def mid_operands_fast(c, first, count):
    """gfx942 down: the B operands of picks first .. first + min(count, 16)
    (column lane % 16 the pick, past them the last) from MID at device scope:
    8 bytes a K block (`mid_word_942`: a lane group's chunks of a step
    together, two 16-byte loads a step), and the pick's scales (MIDS: f32
    2^(code - 120), `ug_mid_store_942`)."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    kc = d.inter_real // 32
    row = first + fx.min(lane % 16, count - 1)
    assert c["rs"].picks * max(d.mid_words, d.inter // 32) < (1 << 24)
    lane_word = fresh(mul_u24(row, d.mid_words, 8 * j))
    bvs = []
    for st in range_constexpr(-(-kc // 4)):
        for h in range_constexpr(2):
            if const_expr(4 * st + 2 * h < kc):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c["mid"].value),
                        lane_word + (st * 32 + 4 * h),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                bvs.append(pair_i64(v[0], v[1]))
                if const_expr(4 * st + 2 * h + 1 < kc):
                    bvs.append(pair_i64(v[2], v[3]))
    base = mul_u24(row, d.inter // 32)
    sxs = []
    for w0 in range_constexpr(0, kc, 4):
        n = min(4, kc - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sxs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sxs += [fx.Int32(v[q]) for q in range(n)]
    return bvs, sxs


@traced
def down_mfma_942(c, j, task, mid, first, count, wop, live):
    """gfx942 `down_mfma`: down task `task` (the CTA's j-th) on a slot of
    U, its picks first .. first + min(count, 16): a K block at a time
    (`fp4_mfma_942`) -> each pick's contribution."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    kc = d.inter_real // 32
    jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sxs = mid
    wd, sc = wop
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for b in range_constexpr(kc):
        codes = [code_byte(sc, q * kc + b) for q in range(4)]
        acc = fp4_mfma_942(acc, wd[b], bvs[b], codes, sxs[b] - 120)
        if const_expr(b % 6 == 5):
            acc = pin_acc(acc)
    pick = c["rs"].pick_at(tab, first + col)
    w = c["rs"].pick_w(tab, pick)
    # The lane's 4 rows are 2 words of ``contrib_store_942``: rows 4 (l / 16)
    # and 4 (l / 16) + 1, then rows 4 (l / 16) + 2 and 4 (l / 16) + 3.
    for h in range_constexpr(2):
        if live & (jj < count):
            contrib_store_942(
                c, j, pick, 2 * (lane // 16) + h, acc[2 * h] * w, acc[2 * h + 1] * w
            )


@traced
def down_mfma_fast(c, j, task, mid, first, count, wop, live, dest=None):
    """gfx942 `down_mfma`: down task `task` (the CTA's j-th) on a slot of
    U, its picks first .. first + min(count, 16): a K block at a time
    (`fp4_mfma_fast`) -> each pick's contribution."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    kc = d.inter_real // 32
    jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sxs = mid
    wd, sc = wop
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    down_fc_store(c, sc[0])
    for b in range_constexpr(kc):
        # rows 4 (lane / 16) .. + 3's factors of block b (`down_fc_store`)
        fv = fx.Vector(
            fx.ptr_load(
                c["fc_get"] + 16 * b, result_type=fx.Vector.make_type(4, fx.Int32)
            )
        )
        fcs = [fx.Int32(fv[q]).bitcast(fx.Float32) for q in range(4)]
        acc = fp4_mfma_fast(acc, wd[b], bvs[b], fcs, sxs[b].bitcast(fx.Float32))
        if const_expr(b % 6 == 5):
            acc = pin_acc(acc)
    pick = c["rs"].pick_at(tab, first + col)
    w = pick_w_942(c, tab, pick)
    # The lane's 4 rows are 2 words of ``contrib_store_942``: rows 4 (l / 16)
    # and 4 (l / 16) + 1, then rows 4 (l / 16) + 2 and 4 (l / 16) + 3.
    # `dest` (own?, extra tile x): an extra unit's go to XDC
    mine, x = dest if dest is not None else (None, None)
    for h in range_constexpr(2):
        word = 2 * (lane // 16) + h
        va, vb = acc[2 * h] * w, acc[2 * h + 1] * w
        if const_expr(dest is None):
            if live & (jj < count):
                contrib_store_942(c, j, pick, word, va, vb)
        else:
            if live & (jj < count):
                if mine:
                    contrib_store_942(c, j, pick, word, va, vb)
                else:
                    xdc_store_942(c, x, pick, word, va, vb)


def fresh_wop(wop):
    """A down task's packed weight words and codes (`down_weights_942`)
    through opaque moves, for a slot's later passes. Each of them then
    converts the FP4 words and unpacks the code bytes again. Without the
    copies LLVM keeps the first pass's converted words and unpacked codes for
    the later passes, and from 18 rows the kernel needs more than 256 VGPRs
    and spills."""
    wd, sc = wop
    return [fresh(w) for w in wd], [fresh(w) for w in sc]


def _flat_words(o):
    """The i32 words of a load tree (lists / tuples of i32 Vectors and
    Int32s), in order."""
    if isinstance(o, (list, tuple)):
        return [w for x in o for w in _flat_words(x)]
    if isinstance(o, fx.Vector):
        return [fx.Int32(o[i]) for i in range(o.type.shape[0])]
    return [fx.Int32(o)]


def _unflat_words(o, words, at):
    """`_flat_words`' inverse against the template tree `o`: (the tree of
    `words` from `at`, the next word)."""
    if isinstance(o, (list, tuple)):
        out = []
        for x in o:
            y, at = _unflat_words(x, words, at)
            out.append(y)
        return (tuple(out) if isinstance(o, tuple) else out), at
    if isinstance(o, fx.Vector):
        n = o.type.shape[0]
        return fx.Vector.from_elements(
            [words[at + i] for i in range(n)], fx.Int32
        ), at + n
    return words[at], at + 1


def down_first_tasks(c, bid):
    """A CTA's down tasks (`run_moe`): its tile, and a shared unit's CTA
    past the extra tiles' count an extra tile's (`down_plan_942`): (the
    tile, the extra one's task -- task 0's past them --, whether it has
    one)."""
    ctas = c["rs"].ctas
    _, xt = down_plan_942(c["rs"])
    down_task = launch_task(bid, DOWN0, ctas)
    x = launch_task(bid, c["rs"].shared0, ctas)
    two = x < xt
    return down_task, two.select(ctas + x, down_task), two


def down_first_loads(c, bid):
    """`stage_down_fast`'s first loads at one token tile, their tree: every
    task's shared rows (`down_shared_loads`; a one-task CTA's second
    task's none), round 0's weights (`down_round0_loads`). The shared
    intermediate's (`dsh_wave_loads`) are `stage_down_fast`'s own, past the
    shared units' (a fixer's ug can start ahead of them)."""
    s, tab = c["S"], c["tab"]
    nu = c["rs"].n_union(tab, s)
    _, xt = down_plan_942(c["rs"])
    t0, t1, two = down_first_tasks(c, bid)
    shops = down_shared_loads(c, [t0])
    return shops, two, t1, down_round0_loads(c, t0, nu, xt)


@traced
def down_first_flat(c, bid):
    """`down_first_loads` as one i32 Vector (`down_first_words` words): a
    fixer issues them under its fix-ups' (`stage_ug_spread`), a worker past
    its column's flag; `stage_down_fast` unpacks them."""
    shops, two, t1, pre = down_first_loads(c, bid)
    tmpl = down_shared_loads(c, [t1])
    x1 = fx.Vector.filled(len(_flat_words(tmpl)), 0, fx.Int32)
    if two:
        x1 = fx.Vector.from_elements(_flat_words(down_shared_loads(c, [t1])), fx.Int32)
    words = _flat_words([shops, pre])
    words += [fx.Int32(x1[i]) for i in range(x1.type.shape[0])]
    return fx.Vector.from_elements(words, fx.Int32)


def down_first_words(c, bid):
    """`down_first_flat`'s word count (a template trace: its loads unused,
    dead)."""
    shops, _, t1, pre = down_first_loads(c, bid)
    return len(_flat_words([shops, pre])) + len(_flat_words(down_shared_loads(c, [t1])))


def down_first_unflat(c, bid, v, n):
    """`down_first_flat`'s words `v` as (shops of the CTA's `n` tasks, pre)
    (`stage_down_fast`); the loads' tree from a template trace (its loads
    unused, dead)."""
    words = [fx.Int32(v[i]) for i in range(v.type.shape[0])]
    shops_t, _, t1, pre_t = down_first_loads(c, bid)
    (shops, pre), at = _unflat_words([shops_t, pre_t], words, 0)
    if const_expr(n > 1):
        sh1, at = _unflat_words(down_shared_loads(c, [t1]), words, at)
        shops = shops + sh1
    return shops, pre


def down_plan_942(rs) -> tuple[int, int]:
    """gfx942 down: (the rounds a wave of `down_rounds_942` runs, the extra
    tiles past the launch's CTAs whose (tile, slot) units every CTA's rounds
    share), or (0, 0) for the round loop (`down_round_loop_942`), where a
    two-task CTA runs an extra tile whole."""
    if not rs.spread:
        return 0, 0
    xt = DOWN_TASKS - rs.ctas
    # a CTA's extra units at most: the xt |U| units dealt round robin
    e_max = -(-xt * rs.max_u // rs.ctas)
    return -(-(rs.max_u + e_max) // WAVES), xt


@traced
def stage_down_942(c, tasks):
    """gfx942 `stage_down`: a slot of U a wave a round (round robin), its
    weights loaded straight into registers, so no LDS scale blocks. The
    shared expert runs first, then the routed slots, then the combine."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    n = len(tasks)
    nu = c["rs"].n_union(tab, s)
    down_shared(c, tasks)
    for rnd in range(0, (nu + WAVES - 1) // WAVES, 1):
        u = wave + WAVES * rnd
        uc = fx.min(u, nu - 1)
        first = c["rs"].slot_first(tab, uc)
        e = c["rs"].union_expert(tab, s, uc)
        wops = [down_weights_942(c, e, task) for task in tasks]
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, [uc])])
        count = c["rs"].slot_first(tab, uc + 1) - first
        mid = mid_operands_942(c, first, count)
        for jt in range_constexpr(n):
            down_mfma_942(c, jt, tasks[jt], mid, first, count, wops[jt], u < nu)
        # A slot of more than MFMA_N picks: its next picks. The down MFMAs read
        # their B operands from MID in global memory, not from an LDS tile, so
        # a pass takes MFMA_N picks even where a token tile (TILE) is smaller.
        if const_expr(s > MFMA_N):
            for j0 in range_constexpr(MFMA_N, s, MFMA_N):
                if j0 < count:
                    more = mid_operands_942(c, first + j0, count - j0)
                    for jt in range_constexpr(n):
                        down_mfma_942(
                            c,
                            jt,
                            tasks[jt],
                            more,
                            first + j0,
                            count - j0,
                            fresh_wop(wops[jt]),
                            u < nu,
                        )
    gpu.barrier()
    for t0, nn in token_tiles(s):
        for jt in range_constexpr(n):
            down_combine(c, tasks[jt], jt, t0, nn)


@traced
def stage_down_fast(c, tasks, early):
    """gfx942 `stage_down`: a slot of U a wave a round (round robin), its
    weights loaded straight into registers, so no LDS scale blocks. The
    shared expert runs first, then the routed slots, then the combine. With
    `down_plan_942`'s rounds a two-task CTA's extra tile comes from the
    other CTAs' units (`xdc_gather_store`), not its own rounds. `early`: the
    first loads issued by the ug stage (`down_first_flat`; None past one
    token tile)."""
    s, tab = c["S"], c["tab"]
    n = len(tasks)
    nu = c["rs"].n_union(tab, s)
    rounds, xt = down_plan_942(c["rs"])
    # the code factors' LDS words, ahead of the rounds' branches
    c = dict(c, **down_fc_addrs(c))
    if const_expr(rounds > 0):
        # one token tile: the shared rows' loads, then round 0's weights, all
        # in flight across the rounds' poll, whose wait is theirs too (vmcnt
        # counts in issue order); the shared rows' GEMV steps under the poll's
        # wait or round 0's MID loads (`down_rounds_942`), their sums in the
        # combine: no shared rows between a CTA's own ug and its rounds
        shops, pre = down_first_unflat(c, c["bid"], early, n)
        smid = dsh_wave_loads(c)
        # the intermediate's loads out ahead of the poll's: its wait is
        # theirs too, not a later one's on the loads past it
        rocdl.sched_barrier(0)
        # a two-task CTA's extra tile, gathered across its last round
        extra = tasks[1] - c["rs"].ctas if n > 1 else None
        down_rounds_942(c, tasks[0], nu, rounds, xt, extra, pre, (shops, smid))
        gpu.barrier()
        # (no merged launch on gfx942: the launch reduces)
        assert not c.get("skip_reduce", False)
        down_tail_942(c, tasks)
        return
    down_shared(c, tasks)
    down_round_loop_942(c, tasks, nu)
    gpu.barrier()
    for t0, nn in token_tiles(s):
        for jt in range_constexpr(n):
            down_combine(c, tasks[jt], jt, t0, nn)


def down_unit_942(c, k, own, nu, xt):
    """Unit k of this CTA's down rounds: its extra units first, unit
    i = bid + k ctas of the xt |U| (slot i / xt of extra tile i % xt) while
    i < xt |U| (the CTA's `ne` of them), then its slots of U, slot k - ne. The
    extra units' contributions (XDC) so land in every CTA's first round, long
    before a combiner gathers them (`xdc_gather_store`). -> (slot, tile,
    own?, live, extra tile index); a unit past both loads a slot again and
    stores nothing."""
    ctas = c["rs"].ctas
    total = nu * xt
    i = c["bid"] + k * ctas
    extra = i < total
    # this CTA's extra units: bid, bid + ctas, .. below total (bid < ctas)
    ne = udiv(total - c["bid"] + (ctas - 1), ctas)
    ko = k - ne
    mine = (ko >= 0) & (ko < nu)
    ic = fx.min(i, total - 1)
    x = umod(ic, xt)
    u = udiv(ic, xt)
    slot = extra.select(u, fx.min(fx.max(ko, 0), nu - 1))
    tile = extra.select(ctas + x, fx.Int32(own))
    return slot, tile, mine, extra | mine, x


def down_round0_loads(c, own, nu, xt):
    """`down_rounds_942`'s round-0 weights of this wave's unit (its first
    and pick count too), issued ahead of the shared rows. Loads only."""
    s, tab, rs = c["S"], c["tab"], c["rs"]
    slot, tile = down_unit_942(c, c["wave"], own, nu, xt)[:2]
    first = rs.slot_first(tab, slot)
    count = rs.slot_first(tab, slot + 1) - first
    e = rs.union_expert(tab, s, slot)
    return first, count, down_weights_fast(c, e, tile)


@traced
def down_rounds_942(c, own, nu, rounds, xt, extra, pre, shared):
    """`stage_down_fast`'s rounds unrolled, `rounds` a wave (round r its unit
    wave + 8 r, `down_unit_942`): the first round's weights in flight across
    one poll of every round's ug flags (a CTA reaches the down stage past its
    own ug, about when the last slots finish; `pre`: issued by the caller,
    `down_round0_loads`, ahead of the shared rows), then each round's weights
    and MID operands issued a round ahead of its MFMAs: one wait a round, not
    the loop's two (its flags, then MID). Own tile `own`'s contributions go
    to LDS, an extra unit's to XDC; `extra` (a two-task CTA's extra tile) is
    gathered from XDC across the last round (`xdc_gather_loads`). The same
    MFMAs in the same order as the loop. `shared` (the shared rows' weights
    and the wave's words of the intermediate, `stage_down_fast`): those words
    into LDS (`dsh_wave_store`) and the wave's shared GEMV step
    (`down_shared_parts`) under the poll's wait, or for a wave whose flags
    are up at its first look in round 0, its MID loads and round 1's
    issued, under those loads."""
    s, wave, tab, rs = c["S"], c["wave"], c["tab"], c["rs"]

    def unit(r):
        return down_unit_942(c, wave + WAVES * r, own, nu, xt)

    def unit_loads(r):
        slot, tile = unit(r)[:2]
        first = rs.slot_first(tab, slot)
        count = rs.slot_first(tab, slot + 1) - first
        e = rs.union_expert(tab, s, slot)
        wop = down_weights_fast(c, e, tile)
        return first, count, wop, mid_operands_fast(c, first, count)

    first, count, wop = pre
    flags = down_ug_flags(c, [unit(r)[0] for r in range(rounds)])
    # `c["poll"]` of the flags, its first look apart: a wave with a flag
    # still down runs its shared step (`down_shared_parts`) under the wait; a
    # wave past its first look (its slots' columns all done) runs it in
    # round 0, under the round's MID loads. Either way the same step, its
    # partial C in RED. No barrier: the waves stay apart.
    tag = c["mb_tag"]
    fv = ug_flags_peek(c, None, flags)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, 2 * len(flags), 2):
            bad = bad | (v[e] != tag)
        return bad

    ball = ballot(pending(fv))
    if ball != 0:
        dsh_wave_store(c, shared[1])
        down_shared_parts(c, shared[0])
    while pending(fv):
        rocdl.s_sleep(1)
        fv = ug_flags_peek(c, None, flags)
    mid = mid_operands_fast(c, first, count)
    for r in range_constexpr(rounds):
        if const_expr(r + 1 < rounds):
            nxt = unit_loads(r + 1)
            # issued here, ahead of this round's MFMAs
            rocdl.sched_barrier(0)
        if const_expr(r == 0):  # noqa: SIM102 (a build-time and a run-time test)
            # a wave past its first look: under round 0's MID loads and
            # round 1's, the wave's words of the intermediate (landed under
            # the poll: no wait but a stale word's), then its shared step
            if ball == 0:
                dsh_wave_store(c, shared[1])
                down_shared_parts(c, shared[0])
        gx = None
        if const_expr(extra is not None and r + 1 == rounds):
            # the extra tile's words, written in every CTA's first round
            gx = xdc_gather_loads(c, extra)
            rocdl.sched_barrier(0)
        _, _, mine, live, x = unit(r)
        dest = (mine, x)
        # a round past the wave's units: no MFMAs (its loads went out)
        if live:
            down_mfma_fast(c, 0, own, mid, first, count, wop, live, dest)
        if const_expr(gx is not None):
            xdc_gather_store(c, extra, gx)
        if const_expr(r + 1 < rounds):
            first, count, wop, mid = nxt


def xdc_pair(c, x, idx):
    """XDC word idx of extra tile x (`xdc_store_942`), clamped into the
    tile's words: its mailbox pair (word, tag) at device scope."""
    words = c["rs"].picks * 8
    return fx.Vector(
        bo.buffer_load(
            rsrc(c["xdc"].value),
            (x * words + fx.min(idx, words - 1)) * 2,
            vec_width=2,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
    )


def xdc_gather_loads(c, x):
    """A two-task CTA's extra tile `x` (past the launch's CTAs): the first
    loads of its thread's XDC words (`xdc_gather_store`). Loads only."""
    words = c["rs"].picks * 8
    return [xdc_pair(c, x, w0 + c["tid"]) for w0 in range(0, words, THREADS)]


@traced
def xdc_gather_store(c, x, vs):
    """`xdc_gather_loads`' words into LDS as task 1's routed contributions
    (`contrib_store_942`'s layout), each re-read until it carries this
    launch's tag: a thread waits on the very words it takes, whichever CTA's
    unit wrote them, so no flag and no store drain on the producers' side.
    The caller's barrier (`stage_down_fast`) precedes their reads."""
    tid, tag = c["tid"], c["mb_tag"]
    words = c["rs"].picks * 8
    for i, w0 in enumerate(range(0, words, THREADS)):
        idx = w0 + tid
        v = vs[i]
        while v[1] != tag:
            rocdl.s_sleep(1)
            v = xdc_pair(c, x, idx)
        if idx < words:
            fx.ptr_store(fx.Int32(v[0]), c["contrib"] + (words + idx))


@traced
def down_round_loop_942(c, tasks, nu):
    """`stage_down_fast`'s rounds as a loop: each round's weights, then its
    slot's ug flags, then its MID operands."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    n = len(tasks)
    for rnd in range(0, (nu + WAVES - 1) // WAVES, 1):
        u = wave + WAVES * rnd
        uc = fx.min(u, nu - 1)
        first = c["rs"].slot_first(tab, uc)
        e = c["rs"].union_expert(tab, s, uc)
        wops = [down_weights_fast(c, e, task) for task in tasks]
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, [uc])])
        count = c["rs"].slot_first(tab, uc + 1) - first
        mid = mid_operands_fast(c, first, count)
        for jt in range_constexpr(n):
            down_mfma_fast(c, jt, tasks[jt], mid, first, count, wops[jt], u < nu)
        # A slot of more than MFMA_N picks: its next picks. The down MFMAs read
        # their B operands from MID in global memory, not from an LDS tile, so
        # a pass takes MFMA_N picks even where a token tile (TILE) is smaller.
        if const_expr(s > MFMA_N):
            for j0 in range_constexpr(MFMA_N, s, MFMA_N):
                if j0 < count:
                    more = mid_operands_fast(c, first + j0, count - j0)
                    for jt in range_constexpr(n):
                        down_mfma_fast(
                            c,
                            jt,
                            tasks[jt],
                            more,
                            first + j0,
                            count - j0,
                            fresh_wop(wops[jt]),
                            u < nu,
                        )


# ---------------------------------------------------------------- down
@traced
def stage_down(c, tasks, dsh_rank=None, early=None):
    """Rows 16 task .. of the hidden output for each of `tasks` (a CTA's one or
    two, run together: a second pass would double the CTA's time): routed
    experts of U (a wave each, round robin), the shared expert, their sum ->
    pushed to every rank. `dsh_rank`: tuned, the shared rows offloaded
    (`dsh_offload` ran them; `dsh_fill` takes a two-task CTA's)."""
    if const_expr(GFX942):
        if const_expr(c["rs"].fast):
            stage_down_fast(c, tasks, early)
        else:
            stage_down_942(c, tasks)
        return
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    n = len(tasks)
    nu = c["rs"].n_union(tab, s)
    sl = c["wsl"] + wave * wsl_words(d)
    sw = down_scale_words(d)
    # slots of U a round: the loads of a round stay the same
    slots = DOWN_R_MAX // n
    per_round = WAVES * slots
    # the shared expert's down projection first: its input is ready long
    # before the routed results, which a CTA mostly waits on here; after the
    # rounds it sat on the path past the last ug task
    if const_expr(dsh_rank is None):
        down_shared(c, tasks)
    if const_expr(down_pipe(c["rs"]) and n in DOWN_PIPE_N):
        down_rounds_pipe(c, tasks, nu, sl, sw, slots, per_round)
        down_sums(c, tasks, dsh_rank)
        return
    for rnd in range(0, (nu + per_round - 1) // per_round, 1):
        # the round's slots of U (wave, wave + WAVES, ...), every load of them
        # and of every task in flight before the first wait: the weights and
        # their scale blocks (no ug result: before the round's ug flags), then
        # the slots' picks' intermediate rows, each lane its pick's straight
        # from MID (``mid_operands``). A slot past U loads the last slot again
        # (L2 hits) and contributes nothing
        us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
        ucs = [fx.min(u, nu - 1) for u in us]
        firsts = [c["rs"].slot_first(tab, u) for u in ucs]
        svs, avs = down_weights(c, tasks, rnd, slots, nu)
        # this round's slots' ug tasks done, not every slot of the wave: the
        # round starts while later slots' ug run
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, ucs)])
        counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
        mids = [mid_operands(c, f, k) for f, k in zip(firsts, counts)]
        for q in range_constexpr(len(svs)):
            scale_block_store(c, svs[q], sl + q * sw)
        for i in range_constexpr(slots):
            for j in range_constexpr(n):
                down_mfma(
                    c,
                    j,
                    tasks[j],
                    sl + (j * slots + i) * sw,
                    mids[i],
                    firsts[i],
                    counts[i],
                    avs[j * slots + i],
                    us[i] < nu,
                )
            # a slot of more than 16 picks: its next pick tile's rows
            if const_expr(s > TILE):
                for j0 in range_constexpr(TILE, s, TILE):
                    if j0 < counts[i]:
                        more = mid_operands(c, firsts[i] + j0, counts[i] - j0)
                        for j in range_constexpr(n):
                            down_mfma(
                                c,
                                j,
                                tasks[j],
                                sl + (j * slots + i) * sw,
                                more,
                                firsts[i] + j0,
                                counts[i] - j0,
                                avs[j * slots + i],
                                us[i] < nu,
                            )
    down_sums(c, tasks, dsh_rank)


def down_sums(c, tasks, dsh_rank):
    """`stage_down`'s end: each task's routed and shared rows summed."""
    c = dict(c, peer_addr=c["push_bases"]().__getitem__) if c["push_bases"] else c
    gpu.barrier()
    if const_expr(dsh_rank is not None):
        dsh_fill(c, dsh_rank)
    for t0, nn in token_tiles(c["S"]):
        for j in range_constexpr(len(tasks)):
            down_combine(c, tasks[j], j, t0, nn)


def mid_rows_to_lds(c, row0, rows, r0, live):
    """MID and MIDS rows row0 .. row0 + rows (a slot's picks) -> LDS `dmid` /
    `dmids` at row - r0, 16 bytes a lane, at device scope. `live`: a slot
    of U."""
    d = c["d"]
    rows_to_lds(c, c["mid"], c["dmid"], d.mid_words * 4, row0, rows, r0, live)
    rows_to_lds(c, c["mids"], c["dmids"], d.inter // 32 * 4, row0, rows, r0, live)


@traced
def rows_to_lds(c, region, lds, rb, row0, rows, r0, live):
    lane = c["lane"]
    base = uniform(fx.Int32(fx.ptrtoint(lds)) + (row0 - r0) * rb)
    nbytes = rows * rb
    for k in range(0, udiv(nbytes + 1023, 1024), 1):
        off = k * 1024 + lane * 16
        if live & (off < nbytes):
            ptr = fx.inttoptr(
                fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                fx.Int64(base + uniform(k * 1024)),
            )
            at, z = row0 * rb + off, fx.Int32(0)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc(region.value), fx.to_llvm_ptr(ptr), fx.Int32(16), at, z, z, CM_DEV
            )


@traced
def down_rounds_pipe(c, tasks, nu, sl, sw, slots, per_round):
    """`stage_down`'s rounds past `DOWN_PIPE_PICKS`, pipelined: round r + 1's
    weights and the first load of its ug flags go out past round r's MID copy
    into LDS (`down_slot`), streaming across its MFMAs. Two rounds an
    iteration, the weights in alternate registers (one loop-carried set is a
    copy at the loop head, which waits for every load of it); a round past
    the last loads and stores nothing. The same MFMAs in the same order."""
    nr = (nu + per_round - 1) // per_round
    w = down_weight_loads(c, tasks, down_experts(c, 0, slots, nu))
    pk = ug_flags_peek(c, down_round_ucs(c, 0, slots, nu))
    for rp in range(0, (nr + 1) // 2, 1):
        wb, pkb = down_round_pipe(c, tasks, nu, sl, sw, slots, per_round, 2 * rp, w, pk)
        w, pk = down_round_pipe(
            c, tasks, nu, sl, sw, slots, per_round, 2 * rp + 1, wb, pkb
        )


@traced
def down_round_pipe(c, tasks, nu, sl, sw, slots, per_round, rnd, w, pk):
    """Round `rnd` of `down_rounds_pipe` on weights `w` and the flags'
    early load `pk`: the next round's (weights, flags' load)."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    n = len(tasks)
    cap = c["pipe_picks"]
    svs, avs = w
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    ucs = [fx.min(u, nu - 1) for u in us]
    firsts = [c["rs"].slot_first(tab, u) for u in ucs]
    # every wave past the last round's reads of the block
    gpu.barrier()
    # the round's ug flags: their first load went out a round ago
    ug_flags_settle(c, ucs, pk)
    counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
    r0 = uniform(c["rs"].slot_first(tab, fx.min(per_round * rnd, nu)))
    r1 = uniform(c["rs"].slot_first(tab, fx.min(per_round * (rnd + 1), nu)))
    # the next weights' expert ids before the copy (LLVM waits for an LDS
    # copy before any later LDS read)
    es = down_experts(c, rnd + 1, slots, nu)
    npk = ug_flags_peek(c, down_round_ucs(c, rnd + 1, slots, nu))
    # this round's scale blocks (loaded a round ago) before the copy: an
    # LDS store past an LDS copy waits for every load before it
    for q in range_constexpr(len(svs)):
        scale_block_store(c, svs[q], sl + q * sw)
    fits = r1 - r0 <= cap
    if fits:
        for i in range_constexpr(slots):
            mid_rows_to_lds(c, uniform(firsts[i]), uniform(counts[i]), r0, us[i] < nu)
    # one issue point for both paths (a load issued in each branch is a
    # register copy at the join, which waits for every load of it)
    nw = down_weight_loads(c, tasks, es)
    # issued here, not sunk into the MFMAs below
    rocdl.sched_barrier(0)
    for i in range_constexpr(slots):
        sls = [sl + (j * slots + i) * sw for j in range(n)]
        ais = [avs[j * slots + i] for j in range(n)]
        for j0 in range_constexpr(0, s, TILE):
            tile = (c, tasks, sls, ais, plus(j0, firsts[i]), counts[i] - j0, r0)
            if const_expr(j0 == 0) or j0 < counts[i]:
                down_slot_pick_tile(*tile, us[i] < nu, fits)
    return nw, npk


def down_round_ucs(c, rnd, slots, nu):
    wave = c["wave"]
    return [fx.min(wave + WAVES * (slots * rnd + i), nu - 1) for i in range(slots)]


def ug_flags_peek(c, ucs, flags=None):
    """The first load of a down round's ug flags (`down_ug_flags`), issued a
    round early: `ug_flags_settle` re-loads only while any is stale."""
    flags = down_ug_flags(c, ucs) if flags is None else flags
    ws = [ld_vec(c["ugf"].value, f * 2, 2, cm=CM_DEV) for f in flags]
    return fx.Vector.from_elements([w[e] for w in ws for e in range(2)], fx.Int32)


@traced
def ug_flags_settle(c, ucs, v):
    """`c["poll"]` of the round's ug flags from their early load `v`: the
    same loads re-issued while a tag is stale."""
    flags = down_ug_flags(c, ucs)
    tag = c["poll"].__self__.tag

    def pending(x):
        bad = x[1] != tag
        for e in range_constexpr(3, 2 * len(flags), 2):
            bad = bad | (x[e] != tag)
        return bad

    while pending(v):
        rocdl.s_sleep(1)
        v = ug_flags_peek(c, ucs, flags)


@traced
def down_slot_pick_tile(c, tasks, sls, avs, first, count, r0, live, fits):
    if fits:  # the round's rows in the LDS block, else from MID in chunks
        down_slot(c, tasks, sls, avs, first, count, live, r0)
    else:
        down_slot(c, tasks, sls, avs, first, count, live)


DOWN_REG_CHUNK = 3  # K steps of MID operands a chunk (``down_slot``)


@traced
def down_slot(c, tasks, sls, avs, first, count, live, r0=None):
    """`down_mfma` of each of `tasks` on one slot, the same MFMAs on the
    same words in the same order: its picks' B operands read from the round's
    LDS block at row - `r0` (`mid_rows_to_lds`) a K step at a time, or
    (`r0` None) loaded from MID `DOWN_REG_CHUNK` K steps at a time."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    n, steps, lds = len(tasks), d.inter // 128, r0 is not None
    sas = [lds_scales_half(sls[j], task_half(tasks[j]), lane, steps) for j in range(n)]
    jj, g = umod(lane, 16), udiv(lane, 16)
    col = fx.min(jj, count - 1)
    row = first + col - r0 if lds else first + col
    lane_word = row * d.mid_words + g * 4
    lane_word = lane_word if lds else fresh(lane_word)
    cbase = mid_code_index(d, row, g, True)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    accs = [[zero for _ in range(DOWN_CHAINS)] for _ in range(n)]

    def operand(st):
        halves = []
        for h in range_constexpr(2):
            at = lane_word + (st * 32 + 16 * h)
            if const_expr(lds):
                v4 = fx.Vector.make_type(4, fx.Int32)
                v = fx.Vector(fx.ptr_load(c["dmid"] + at, result_type=v4))
            else:
                v = ld_vec(c["mid"].value, at, 4, cm=CM_DEV)
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                past = st * 128 + 64 * h + 16 * g >= d.inter_real
                v = fx.Vector.from_elements(
                    [past.select(fx.Int32(0), v[q]) for q in range(4)], fx.Int32
                )
            halves.append(v)
        bv = fp8_operand(halves)
        if const_expr(lds):
            sb = fx.ptr_load(c["dmids"] + (cbase + st))
        else:
            sb = fx.Int32(ld_vec(c["mids"].value, cbase + st, 1, cm=CM_DEV))
        if const_expr((st + 1) * 128 > d.inter_real):
            past = (4 * st + g) * 32 >= d.inter_real
            sb = past.select(fx.Int32(UNIT_SCALE), sb)
        return bv, sb

    chunk = 1 if lds else DOWN_REG_CHUNK
    for c0 in range_constexpr(0, steps, chunk):
        sts = list(range(c0, min(steps, c0 + chunk)))
        ops = [operand(st) for st in sts]
        for (bv, sb), st in zip(ops, sts):
            for j in range_constexpr(n):
                hh = st % DOWN_CHAINS
                accs[j][hh] = mfma_scaled(
                    avs[j][st], bv, accs[j][hh], sas[j][st], sb, FP4, FP8
                )
    pick = c["rs"].pick_at(tab, first + col)
    for j in range_constexpr(n):
        acc = accs[j][0]
        for hh in range_constexpr(1, DOWN_CHAINS):
            acc = acc + accs[j][hh]
        for q in range_constexpr(4):
            r = 4 * udiv(lane, 16) + q
            if live & (jj < count):
                contrib_store(c, j, pick * 16 + r, acc[q])


@traced
def take_down_rank(c):
    """This CTA's arrival rank at the down stage (DQ, a word a tag): which
    CTAs take the extra tiles. A tile's result is the same whichever CTA
    computes it."""
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        rank = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(fx.Int32(rank), c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


def down_weights(c, tasks, rnd, slots, nu):
    """Round `rnd`'s weights of `stage_down`: each (task, slot)'s scale block
    and weight operands, this wave's slots of U (a slot past U: the last's).
    Loads only."""
    s, wave, tab, a, d = c["S"], c["wave"], c["tab"], c["args"], c["d"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    es = [c["rs"].union_expert(tab, s, fx.min(u, nu - 1)) for u in us]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * 16, d.down_scale_cols)
        for task in tasks
        for e in es
    ]
    avs = [
        fp4_tile_weights(
            c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
        )
        for task in tasks
        for e in es
    ]
    return svs, avs


def down_experts(c, rnd, slots, nu):
    """Round `rnd`'s (expert, slot of U) of this wave's slots
    (`down_weights`; a slot past U: the last's, not live)."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    return [(c["rs"].union_expert(tab, s, fx.min(u, nu - 1)), u < nu) for u in us]


def down_weight_loads(c, tasks, es):
    """`down_weights`' loads for (expert, live) `es`; a slot past U loads
    nothing (`oob`)."""
    a, d = c["args"], c["d"]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + t * 16, d.down_scale_cols, live)
        for t in tasks
        for e, live in es
    ]
    k, ss = d.inter, d.inter // 128
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, k, t, 0, ss, d.inter_real, live)
        for t in tasks
        for e, live in es
    ]
    return svs, avs


def mid_operands(c, first, count):
    """The MFMA B operands of picks first .. first + min(count, 16) (column
    lane % 16 the pick, past them the last): each K step's two 16-byte halves
    of the lane's MID row and its group's code, loaded at device scope straight into
    registers -- no LDS block a slot, so a round holds more slots."""
    lane, d, tuned = c["lane"], c["d"], c["rs"].tuned
    j = udiv(lane, 16, tuned)
    row = first + fx.min(umod(lane, 16, tuned), count - 1)
    steps = d.inter // 128
    # the step's constant after an opaque lane word folds into the immediate
    # offset; summed with j * 4 it was a hoisted VGPR a step (spill)
    lane_word = fresh(row * d.mid_words + j * 4)
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["mid"].value),
                    lane_word + (st * 32 + 16 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                # columns past the rank's real intermediate (the loader pads
                # it with zero weights) are never written: stale bytes, which
                # a NaN pattern would carry through the zero weights
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = fx.Vector.from_elements(
                    [past.select(fx.Int32(0), v[q]) for q in range(4)], fx.Int32
                )
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step: contiguous in MIDS (``mid_code_index``),
    # 4 a load -- a load a step was 5 of a slot's 16 load instructions, and the
    # stage is load-issue bound (probe ``harness/down_probe.py``: -8 %)
    base = mid_code_index(d, row, j, tuned)
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [fx.Int32(v[k]) for k in range(n)]
    for st in range_constexpr(steps):
        if const_expr((st + 1) * 128 > d.inter_real):
            # a group past the real intermediate has no code written either
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st] = past.select(fx.Int32(UNIT_SCALE), sbs[st])
    return bvs, sbs


def mid_code_index(d, row, group, unsigned=False):
    """MIDS word of pick row `row`'s MXFP8 group `group` (32 columns): a K
    step's 4 groups apart, so the steps of one group % 4 lie together
    (`mid_operands`' lane j reads groups j, j + 4, ..). `unsigned`: the
    index math as shifts and masks (`udiv`)."""
    steps = d.inter // 128
    return (
        row * (d.inter // 32)
        + umod(group, 4, unsigned) * steps
        + udiv(group, 4, unsigned)
    )


def down_ug_flags(c, ucs):
    """This lane's ug flags of a down round's slots `ucs`: flag f a (slot,
    pick tile past one token tile, part), a tile past the slot's repeating its
    last; lane l takes flags l, l + 64, .. (TP2's 18 parts a tile, 48 rows:
    108 flags a round)."""
    rs = c["rs"]
    ug_parts = rs.ug_parts
    per_slot = rs.slot_tiles * ug_parts if rs.multi else rs.ugf_parts
    n = len(ucs) * per_slot
    return [
        _down_ug_flag(c, ucs, fx.min(c["lane"] + 64 * j, n - 1), per_slot)
        for j in range(-(-n // 64))
    ]


def _down_ug_flag(c, ucs, f, per_slot):
    rs, tab = c["rs"], c["tab"]
    ug_parts, tuned = rs.ug_parts, rs.tuned
    mine = ucs[0]
    for i in range_constexpr(1, len(ucs)):
        mine = (udiv(f, per_slot, tuned) == i).select(ucs[i], mine)
    if const_expr(not rs.multi):
        parts = rs.ugf_parts
        return mplan.ug_flag(mine, umod(f, parts, tuned), parts)
    tile0 = rs.tile_first(tab, mine)
    tiles = rs.tile_first(tab, mine + 1) - tile0
    return mplan.ug_flag(
        mplan.polled_tile(
            tile0, tiles, udiv(umod(f, per_slot, tuned), ug_parts, tuned)
        ),
        umod(f, ug_parts, tuned),
        ug_parts,
    )


def down_shared_loads(c, tasks):
    """`down_shared`'s weights of `tasks`, every one in flight. Loads only."""
    a, d = c["args"], c["d"]
    return [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)
        for task in tasks
    ]


@traced
def down_shared(c, tasks, put_unit=None):
    """Each of `tasks`' rows of the shared expert's down projection
    (its MXFP8 intermediate, `load_smid_tile`) for every
    token, bf16 -> LDS `sdl[task][token][16 rows]` (`down_combine`):
    every task's weights in flight first. `put_unit`: the last task's rows
    also to SDX unit `put_unit` (`dsh_offload`)."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    a = c["args"]
    shops = [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)
        for task in tasks
    ]
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(len(tasks)):
            gemv_fp8_mfmas(
                c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
            )
            gpu.barrier()
            if tid < ROWS * nn:
                if const_expr(c["rs"].tuned):
                    rr, tt = umod(tid, ROWS), udiv(tid, ROWS)
                    v = row_sum(red, rr, tt)
                    at = (j * s + plus(t0, tt)) * ROWS + rr
                else:
                    v = row_sum(red, tid % ROWS, tid // ROWS)
                    at = (j * s + plus(t0, tid // ROWS)) * ROWS + tid % ROWS
                fx.ptr_store(bf16_round(v).bitcast(fx.Int32), c["sdl"] + at)
                if const_expr(put_unit is not None and j == len(tasks) - 1):
                    c["put"](
                        c["sdx"],
                        (put_unit * s + plus(t0, tt)) * ROWS + rr,
                        bf16_round(v),
                    )
            gpu.barrier()


# RED words a task's shared-row partials take (`down_shared_parts`): a wave's
# 16x16 accumulator each
DSH_RED = WAVES * 64 * 4


@traced
def down_shared_parts(c, shops):
    """`down_shared`'s GEMVs at one token tile without its sums: task j's
    (weights `shops[j]`) against the shared intermediate in LDS, each wave's
    partial C to RED from word j `DSH_RED` (`gemv_fp8_mfmas`), for
    `tail_sum_942`'s sums -- `down_shared`'s steps and order. A wave
    reads only the words it stored (`dsh_wave_store`); a wave past the K
    steps (whose MFMAs `gemv_fp8_mfmas` scales by 0: exactly +0.0 from
    finite operands) stores +0.0 without them. No barrier: the combine's
    precedes their reads."""
    d, wave, lane = c["d"], c["wave"], c["lane"]
    steps = -(-d.sh_inter // 128)
    assert steps < WAVES
    for j in range_constexpr(len(shops)):
        red = c["red"] + j * DSH_RED
        xl, xsl = c["shared_xl"], c["shared_xsl"]
        if wave < steps:
            gemv_fp8_mfmas(c, d.sh_inter, xl, xsl, red, shops[j], rows=c["S"])
        else:
            zero = fx.Vector.filled(4, 0.0, fx.Float32)
            fx.ptr_store(zero, red + (wave * 64 + lane) * 4)


# a shared GEMV K step's MXFP8 words and E8M0 codes (128 K): wave w's of
# each token's row (`gemv_fp8_mfmas`, step w)
DSH_STEP_WORDS, DSH_STEP_CODES = 32, 4


def dsh_wave_elems(c):
    """`load_smid_tile`'s elements at one token tile that this wave's shared
    GEMV step reads (wave w: words 32 w .. of each token's row, codes 4 w ..,
    clamped into the row),
    this lane's: [(region, elements, LDS destination, row width, element,
    needed)]; a lane past them takes the last element, not stored."""
    s, d, lane, wave = c["S"], c["d"], c["lane"], c["wave"]
    out = []
    for region, per, row, dst in (
        ("smq", DSH_STEP_WORDS, d.sh_inter // 4, c["shared_xl"]),
        ("smc", DSH_STEP_CODES, d.sh_inter // 32, c["shared_xsl"]),
    ):
        n = s * row
        for e0 in range(0, s * per, 64):
            e = e0 + lane
            t = udiv(e, per)
            k = wave * per + umod(e, per)
            need = (e < s * per) & (k < row)
            out.append((region, n, dst, row, fx.min(t * row + k, n - 1), need))
    return out


def dsh_wave_loads(c):
    """`dsh_wave_elems`' first loads (`dsh_wave_store`). Loads only."""
    elems = dsh_wave_elems(c)
    return [dsh_smid_pair(c, region, n, u) for region, n, _, _, u, _ in elems]


@traced
def dsh_wave_store(c, vs):
    """`dsh_wave_loads`' elements into LDS where `load_smid_tile` stores
    them, each re-read until it carries this launch's tag. No barrier: a
    wave reads only its own (`down_shared_parts`), and its LDS accesses run
    in order."""
    tag = c["mb_tag"]
    for (region, n, dst, row, u, need), v in zip(dsh_wave_elems(c), vs):
        while need & (v[1] != tag):
            rocdl.s_sleep(1)
            v = dsh_smid_pair(c, region, n, u)
        if need:
            fx.ptr_store(fx.Int32(v[0]), dst + lds_at(u, row))


@traced
def down_combine(c, task, j, t0, n):
    """Down task `task` (the CTA's j-th) for tokens t0 .. t0 + n: the routed
    contributions summed in bf16 in each token's top-k order, plus the shared expert's
    (`down_shared`), the sum pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk, tuned = c["rs"].topk, c["rs"].tuned
    if tid < ROWS * n:
        r = umod(tid, ROWS, tuned)
        tl = udiv(tid, ROWS, tuned)
        t = plus(t0, tl)
        shared = fx.ptr_load(c["sdl"] + ((j * s + t) * ROWS + r)).bitcast(fx.Float32)
        # aiter's stage 2 adds each bf16(v * w) into a bf16 buffer: a rounding
        # at every add (its order is the atomics'; here top-k order)
        routed = fx.Float32(0.0)
        for k in range_constexpr(topk):
            if const_expr(GFX942):
                vw = contrib_load_942(c, j, t * topk + k, r)
            else:
                w = c["rs"].route_w(tab, s, t, k)
                v = contrib_load(c, j, (t * topk + k) * 16 + r)
                vw = bf16_round(v * w)
            routed = bf16_round(routed + vw)
        fx.ptr_store(bf16_round(routed + shared), c["pair"] + tid)
    gpu.barrier()
    if tid < ROWS * n // 2:
        rp = umod(tid, ROWS // 2, tuned)
        tl = udiv(tid, ROWS // 2, tuned)
        t = plus(t0, tl)
        v0 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp))
        v1 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp + 1))
        col = task * ROWS + 2 * rp
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(c["rs"].fast):
                # TP8: the FFN region by down task
                at = 2 * task_pair(c["rank"], task, t, s, rp)
            else:
                at = 2 * region_pair(c["rank"], t, s, col)
            c["put_bf"](dst, at, [v0, v1])
    gpu.barrier()


@traced
def down_push(c, t, col, v0, v1, live=True):
    """Token `t`'s output columns `col`, `col` + 1 (bf16 `v0`, `v1`) to
    every rank's FFN region (`live`: where true)."""
    for p in range_constexpr(c["d"].tp):
        if live:
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            c["put_bf"](dst, 2 * region_pair(c["rank"], t, c["S"], col), [v0, v1])


def tail_lane_942(tasks, x, per):
    """Item x (0 <= x < `per` len(tasks)) of a CTA's one or two tasks of
    `per` items each: (task index j, the item in the task, the task), by a
    compare where `udiv` would divide."""
    if const_expr(len(tasks) == 1):
        return fx.Int32(0), x, tasks[0]
    assert len(tasks) == 2
    two = x >= per
    return (
        two.select(fx.Int32(1), fx.Int32(0)),
        two.select(x - per, x),
        two.select(tasks[1], tasks[0]),
    )


def tail_sel_942(tid):
    """The v_perm_b32 selector of a thread's half of a `contrib_store_942`
    word (row r = tid's parity: m is even): its bytes 0, 1 (r even) or 2, 3
    in the high half, zeros below -- `bf_lo` / `bf_hi`'s bits."""
    return fx.Int32(0x01000C0C) | (mul_u24(tid & 1, 0x0202) << 16)


def task_pair_942(src, task, t, s, rp):
    """`task_pair` with 24-bit products (`mul_u24`: the pairs below 2^24)."""
    assert (2 * DOWN_TASKS * s + s) * (ROWS // 2) * 8 < (1 << 24)
    return mul_u24(mul_u24(task, s, t), ROWS // 2, rp) + src * (
        DOWN_TASKS * s * (ROWS // 2)
    )


def tail_loads_942(c, j, r, tt):
    """`tail_sum_942`'s LDS words of task j's row r, token tt: the waves'
    shared-row partials (RED) and the top-k contribution words. Loads only."""
    rs = c["rs"]
    topk = rs.topk
    red = c["red"] + j * DSH_RED + ((16 * (r >> 2) + tt) * 4 + (r & 3))
    parts = [fx.ptr_load(red + w * 64 * 4) for w in range(WAVES)]
    base = c["contrib"] + (j * (rs.picks * 8) + mul_u24(tt, topk * 8, r >> 1))
    words = [fx.Int32(fx.ptr_load(base + 8 * k)) for k in range(topk)]
    return parts, words


def tail_sum_from_942(parts, words, sel):
    """`tail_sum_942`'s sums of its words (`tail_loads_942`)."""
    tot = fx.Float32(0.0)
    for w in range_constexpr(WAVES):
        tot = tot + parts[w]
    shared = bf16_round(tot)
    routed = fx.Float32(0.0)
    for k in range_constexpr(len(words)):
        w = words[k]
        vw = fx.Int32(rocdl.perm_b32(w, w, sel)).bitcast(fx.Float32)
        # (the first add is exact: 0 + a bf16 value)
        routed = routed + vw if k == 0 else bf16_round(routed + vw)
    return bf16_round(routed + shared)


def tail_sum_942(c, j, r, tt, sel):
    """`down_combine`'s sum of task j's row r, token tt, bit for bit, from
    the waves' partials (`down_shared_parts`): the shared row's in wave order
    from +0.0 (`row_sum`) -> bf16; the routed contributions (`contrib_load_942`, the
    word's half by `sel`) in top-k order from +0.0, bf16 at every add (the
    first add's an identity: 0 + a bf16 value is one), then routed + shared
    -> bf16, as f32. Every LDS word in flight before the first add (LLVM
    would otherwise issue them a few at a time between the adds)."""
    parts, words = tail_loads_942(c, j, r, tt)
    rocdl.sched_barrier(0)
    return tail_sum_from_942(parts, words, sel)


def tail_gaddr(base, off):
    """The 64-bit global address `base` (uniform) + `off` bytes (per lane),
    each half through `fresh`: a VGPR address, which LLVM would otherwise
    fold into a store's SGPR base (a v_readlane of spilled SGPRs and an
    s_nop before every store)."""
    v = base + fx.Int64(fx.Uint32(off))
    lo = fresh(fx.Int32(v))
    hi = fresh(fx.Int32(v >> 32))
    return (fx.Int64(fx.Uint32(hi)) << 32) | fx.Int64(fx.Uint32(lo))


def global_ptr(a):
    """`a` (an Int64 global address) as an LLVM global pointer."""
    return llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(a))
    ).result


def put_bf_at(tag, a, vs):
    """`Mailbox.put_bf` of two bf16-exact f32 `vs` (low 16 bits zero, a NaN
    quiet) as one 64-bit global store at system scope (atomic monotonic: sc0
    sc1, as `CM_SYS`) at the pair's address `a` (`tail_gaddr`): the pair's
    word (`bf16_hi_pair`, the bits of its RNE conversion of such values),
    then the tag, as the buffer store's."""
    w = bf16_hi_pair(vs[0], vs[1])
    v = (fx.Int64(fx.Uint32(fx.Int32(tag))) << 32) | fx.Int64(fx.Uint32(w))
    llvm.StoreOp(
        as_ir_value(v),
        global_ptr(a),
        alignment=8,
        ordering=llvm.AtomicOrdering.monotonic,
    )


def ffn_pair_942(rsc, dw, so):
    """One mailbox pair of this rank's FFN region (`ffn_poll_942`)."""
    return fx.Vector(
        bo.buffer_load(
            rsc, dw, vec_width=2, dtype=T.i32, cache_modifier=CM_SYS, soffset_bytes=so
        )
    )


@traced
def ffn_poll_942(c, dw, soffs, between):
    """This rank's FFN region: the mailbox pairs at dword `dw` past each of
    the byte offsets `soffs` (uniform: SGPR soffsets, a source rank's
    each), re-read together until every tag is this launch's -> (their value
    words, `between()`: run past the first pass's loads, under their round
    trip) (`Mailbox.poll`'s, one round trip a pass)."""
    tag = c["mb_tag"]
    rsc = rsrc(preg(c["sym"], c["ffn_off"], "ffn").value)
    nw = 2 * len(soffs)

    def load_all():
        words = []
        for so in soffs:
            w = ffn_pair_942(rsc, dw, so)
            words += [w[0], w[1]]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    v = load_all()
    x = between()
    while pending(v):
        rocdl.s_sleep(TAIL_SLEEP)
        v = load_all()
    return [fx.Int32(v[2 * e]) for e in range(len(soffs))], x


def tail_out_942(c, t, task, rp):
    """`out`'s address of (token t, down task `task`, pair rp): columns
    16 task + 2 rp, + 1 (`tail_gaddr`: computed ahead of the poll)."""
    return tail_gaddr(
        c["args"]["out"], mul_u24(t, HIDDEN // 2, mul_u24(task, ROWS // 2, rp)) * 4
    )


def tail_store_942(words, oaddr):
    """The TP ranks' bf16 pair words of a pair, rank order: summed in fp32
    from rank 0's (`sum_partials`) -> bf16 -> one dword at `oaddr`
    (`tail_out_942`)."""
    acc0, acc1 = bf_lo(words[0]), bf_hi(words[0])
    for src in range_constexpr(1, len(words)):
        acc0 = acc0 + bf_lo(words[src])
        acc1 = acc1 + bf_hi(words[src])
    llvm.StoreOp(
        as_ir_value(bf16_pair(acc0, acc1).bitcast(fx.Int32)),
        global_ptr(oaddr),
        alignment=4,
    )


@traced
def tail_push_942(c, tasks):
    """gfx942, one token tile: `down_combine`'s sums and pushes in one pass,
    no barrier. Thread `TAIL_PUSH0` + a (task, token,
    row) sums as `tail_sum_942`, its pair's address on every rank computed
    under the sum's LDS words; the even row's thread takes its odd
    neighbour's sum (DPP) and pushes the pair to every rank (`task_pair`):
    `put_bf_at`'s global stores, back to back."""
    s, tid, d = c["S"], c["tid"], c["d"]
    rank = c["rank"]
    nt, m = len(tasks), ROWS * s
    assert nt <= 2 and TAIL_PUSH0 + nt * m <= THREADS and TAIL_PUSH0 % 64 == 0
    tag = c["mb_tag"]
    x = tid - TAIL_PUSH0
    if (tid >= TAIL_PUSH0) & (x < nt * m):
        j, i, task = tail_lane_942(tasks, x, m)
        r, tt = i & (ROWS - 1), i >> 4
        at = 2 * task_pair_942(rank, task, tt, s, r >> 1)
        parts, words = tail_loads_942(c, j, r, tt)
        off = at * 4 + c["ffn_off"]
        gas = [tail_gaddr(c["peer_addr"](p), off) for p in range(d.tp)]
        rocdl.sched_barrier(0)
        v0 = tail_sum_from_942(parts, words, tail_sel_942(tid))
        v1 = xshfl(v0, 1)
        if (tid & 1) == 0:
            for p in range_constexpr(d.tp):
                put_bf_at(tag, gas[p], [v0, v1])


@traced
def down_tail_942(c, tasks):
    """gfx942, one token tile: `tail_push_942` and the all-reduce of the CTA's
    own tasks in one pass. Waves that issue no remote store poll the other
    ranks' words of the pairs (`ffn_poll_942`; this rank's slot reads
    another's again) and sum them with this rank's in rank order
    (`tail_store_942`): the same sums and the same `out` as `stage_reduce`.
    A two-task CTA's pairs waves 0 and 4 poll (SIMD 0: the pushes run on
    waves 1 .. 3); a one-task CTA's wave 4. This rank's pair the reducer
    sums itself (`tail_sum_942`, its two rows) under its first poll's round
    trip, through `fresh` (LLVM would otherwise sink the sums past the
    poll's loop, their only use there): no barrier."""
    s, tid, d = c["S"], c["tid"], c["d"]
    tp, rank = d.tp, c["rank"]
    nt, m = len(tasks), ROWS * s
    half = m // 2
    assert nt * half <= 64 + 32 and TAIL_R0 + half <= THREADS and tp % 2 == 0
    tail_push_942(c, tasks)
    if const_expr(nt == 2):
        q = (tid < 64).select(tid, tid - 192)
        live = ((tid < 64) | ((tid >= TAIL_R0) & (tid < TAIL_R0 + 32))) & (
            q < nt * half
        )
    else:
        q = tid - TAIL_R0
        live = (tid >= TAIL_R0) & (q < half)
    if live:
        j, i, task = tail_lane_942(tasks, q, half)
        tt, rp = i >> 3, i & (ROWS // 2 - 1)
        per = DOWN_TASKS * s * (ROWS // 2) * 8
        alt = (rank ^ 1) * per
        soffs = [(rank == src).select(alt, fx.Int32(src * per)) for src in range(tp)]
        oaddr = tail_out_942(c, tt, task, rp)
        own = lambda: fresh(
            bf16_hi_pair(
                tail_sum_942(c, j, 2 * rp, tt, fx.Int32(0x01000C0C)),
                tail_sum_942(c, j, 2 * rp + 1, tt, fx.Int32(0x03020C0C)),
            )
        )
        dw = 2 * task_pair_942(0, task, tt, s, rp)
        ws, mine = ffn_poll_942(c, dw, soffs, own)
        words = [(rank == src).select(mine, ws[src]) for src in range(tp)]
        tail_store_942(words, oaddr)


@traced
def down_mfma(c, j, task, sl, mid, first, count, av, live):
    """Down task `task` (the CTA's j-th) on a slot of U: the routed MFMA of its
    picks first .. first + min(count, 16) (their B operands `mid`:
    `mid_operands`; the scale block in `sl`), each pick's contribution."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    if const_expr(c["rs"].tuned):
        sas = lds_scales_half(sl, task_half(task), lane, d.inter // 128)
        jj = umod(lane, 16)
    else:
        sas = lds_scales(
            sl, task % 2 * 16 + lane % 16, lane, 0, d.inter // 128, d.down_scale_cols
        )
        jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    # the K steps on DOWN_CHAINS accumulators in turn, summed in order: one
    # chain put every FP8-rate MFMA's latency in series
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * (lane // 16) + q
        if live & (jj < count):
            contrib_store(c, j, pick * 16 + r, acc[q])


def dsh_smid_pair(c, region, n, u):
    """Element u (clamped) of a `load_smid_tile` span: its mailbox pair."""
    return ld_vec(c[region].value, fx.min(u, n - 1) * 2, 2, cm=CM_DEV)


@traced
def dsh_fill(c, rank):
    """A two-task CTA (arrival `rank` < extra) of the shared offload: both its
    tiles' shared rows (its own: unit extra + rank, its extra: unit rank) polled
    from SDX into LDS `sdl[j][token][16 rows]`, one batch."""
    s, tid = c["S"], c["tid"]
    extra = DOWN_TASKS - BLOCKS
    per = s * ROWS
    if rank < extra:
        idxs = [plus(pas, tid) for pas in range(0, 2 * per, THREADS)]
        specs = []
        for idx in idxs:
            ic = fx.min(idx, 2 * per - 1)
            unit = (ic < per).select(rank + extra, rank)
            specs.append((c["sdx"], unit * per + umod(ic, per), 1))
        got = c["poll"](specs)
        for i in range_constexpr(len(idxs)):
            if idxs[i] < 2 * per:
                fx.ptr_store(fx.Int32(got[i][0]), c["sdl"] + idxs[i])
    gpu.barrier()


@traced
def dsh_offload(c, own, rank):
    """The shared offload by arrival rank: a two-task CTA publishes its own
    tile (DPB); a one-task CTA of rank extra .. 3 extra runs its own tile's
    shared rows and offloaded unit rank - extra (-> SDX); the rest their own."""
    tid = c["tid"]
    extra = DOWN_TASKS - BLOCKS
    u = rank - extra
    if rank < extra:
        if tid == 0:
            c["put"](c["dpb"], rank, own)
    elif u < DSH_UNITS:
        if tid == 0:
            fx.ptr_store((fx.Int32(BLOCKS) + u).bitcast(fx.Float32), c["pair"])
        if u >= extra:
            got = c["poll"]([(c["dpb"], fx.max(u - extra, 0), 1)])
            if tid == 0:
                fx.ptr_store(got[0][0].bitcast(fx.Float32), c["pair"])
        gpu.barrier()
        off = fx.ptr_load(c["pair"]).bitcast(fx.Int32)
        gpu.barrier()
        down_shared(c, [own, off], put_unit=u)
    else:
        down_shared(c, [own])


def contrib_store(c, j, i, v):
    """Task j's routed contribution word i (`[pick (t, k)][16 rows]` f32 bits)."""
    fx.ptr_store(v.bitcast(fx.Int32), c["contrib"] + (j * c["rs"].picks * 16 + i))


def contrib_load(c, j, i):
    return fx.ptr_load(c["contrib"] + (j * c["rs"].picks * 16 + i)).bitcast(fx.Float32)


def contrib_store_942(c, j, pick, word, a, b):
    """gfx942: task j's routed contribution of `pick` (t topk + k), rows
    2 word and 2 word + 1, as bf16(a) and bf16(b) in one word (`[pick][8
    words]`). `a` and `b` are the rows' f32 sums already times the pick's
    route weight. `down_combine` rounds exactly that product to bf16 on
    gfx950, so it adds the same values here, and the contributions take half
    the LDS. Without that the gfx942 kernels need more than 64 KB of LDS from
    36 rows on."""
    at = j * c["rs"].picks * 8 + pick * 8 + word
    fx.ptr_store(bf16_pair(a, b).bitcast(fx.Int32), c["contrib"] + at)


def xdc_store_942(c, x, pick, word, a, b):
    """`contrib_store_942`'s word of extra tile x (past the launch's CTAs)
    to XDC (`down_rounds_942`), a mailbox pair at device scope, which
    `xdc_gather_store` polls."""
    c["put_words"](
        c["xdc"],
        (x * c["rs"].picks + pick) * 8 + word,
        [bf16_pair(a, b).bitcast(fx.Int32)],
    )


def contrib_load_942(c, j, pick, r):
    """Row `r` of `contrib_store_942`'s word: bf16(v w) as f32."""
    w = fx.ptr_load(c["contrib"] + (j * c["rs"].picks * 8 + pick * 8 + r // 2))
    return (r % 2 == 0).select(bf_lo(w), bf_hi(w))


# ------------------------------------------------------- down by queue units
# (`RouteShape.down_y`; adapted from ROCm/ATOM 0d1da623 kernels/moe.py
# `run_down_y`, MIT): MID and each pick's bf16 contribution (DY) as tagged
# pairs; queue units of (slot, hidden block) and the shared expert's down.
SHARED_DOWN_TASKS_TILE = 16
SHARED_DOWN_TASKS = 2
SHARED_DOWN_AHEAD = 4
# shared expert shares a rank narrower than this run as wide units
SHARED_DOWN_WIDE_BELOW = 512
# a routed unit's weight tiles a wave holds (a 16-row task's K steps each)
DOWN_Y_WAVE_TILES = 20


def shared_down_wide(rs) -> bool:
    """Whether the shared expert's down runs as 256-row units, first in the
    queue: one token tile, a narrow share."""
    return not rs.multi and rs.dims.sh_inter < SHARED_DOWN_WIDE_BELOW


def shared_down_tasks(rs) -> int:
    """The shared expert's down tasks a queue unit."""
    return SHARED_DOWN_TASKS_TILE if shared_down_wide(rs) else SHARED_DOWN_TASKS


def shared_down_units(rs) -> int:
    return DOWN_TASKS // shared_down_tasks(rs)


def down_y_wave_tasks(d) -> int:
    """A routed unit's adjacent 16-row tasks a wave: whole 32-row scale blocks,
    `DOWN_R_MAX` at most, their weights within DOWN_Y_WAVE_TILES."""
    fit = DOWN_Y_WAVE_TILES // (d.inter // 128) // 2 * 2
    return max(2, min(2 * DOWN_R_MAX, fit))


def down_y_unit_blocks(d) -> int:
    """A slot's routed units (hidden blocks of `down_y_wave_tasks` tasks a
    wave)."""
    return DOWN_TASKS // (WAVES * down_y_wave_tasks(d))


@traced
def put_lds_live(ptr, v, live):
    if live:
        fx.ptr_store(v, ptr)


def down_zero():
    """A down slot's accumulators: the K steps on `DOWN_CHAINS` of them in
    turn, summed in order."""
    return [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]


def down_chains(c, half, sl, mid, av, accs):
    """`accs` through the K steps of a down task (16-row half `half` of the
    32-row scale block in `sl`; weights `av`, B operands `mid`): step i on
    chain i % `DOWN_CHAINS`, as `down_mfma`."""
    sas = lds_scales_half(sl, half, c["lane"], len(av))
    bvs, sbs = mid
    accs = list(accs)
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    return accs


def _take_queue(c, name):
    """Thread 0's atomic on this launch's word of counter `name`."""
    at = c[name].value + fx.Int64(fresh(c["tag"]) * 4)
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
    return fx.Int32(fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent"))


@traced
def take_down_unit(c):
    """This CTA's next down unit from the launch's queue (`dnq`, a word a tag,
    counting from 0), as `take_ug_task`."""
    if c["tid"] == 0:
        fx.ptr_store(_take_queue(c, "dnq"), c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@traced
def take_down_rank_unit(c):
    """This CTA's arrival rank at the down stage (`dq`: which CTAs take a second
    task) and its first down unit (`dnq`) in one round trip: thread 0's two
    atomics back to back, handed over in one LDS word (rank | unit << 16)."""
    slot = c["tab"] + c["rs"].queue0
    gpu.barrier()
    if c["tid"] == 0:
        rank = _take_queue(c, "dq")
        unit = _take_queue(c, "dnq")
        fx.ptr_store((rank & fx.Int32(0xFFFF)) | (unit << fx.Int32(16)), slot)
    gpu.barrier()
    v = fx.Int32(fx.ptr_load(slot))
    return v & fx.Int32(0xFFFF), v >> fx.Int32(16)


@traced
def run_down_y(c, tasks, unit):
    """Down units from the launch's queue (DNQ), starting at `unit` (this
    CTA's first take), then the combine of this CTA's `tasks` (`down_y_combine`)."""
    blocks = down_y_unit_blocks(c["d"])
    rs, tab = c["rs"], c["tab"]
    n_union = rs.n_union(tab, c["S"])
    # a slot's units, or past one token tile a pick tile's
    routed = (rs.tile_first(tab, n_union) if rs.multi else n_union) * blocks
    shared = shared_down_units(rs)
    total = routed + shared
    sl = c["wsl"] + c["wave"] * wsl_words(c["d"])
    unit = fx.Int32(unit)
    while unit < total:
        down_y_run(c, unit, sl, routed, shared)
        unit = take_down_unit(c)
    c = dict(c, peer_addr=c["push_bases"]().__getitem__) if c["push_bases"] else c
    for pas in range_constexpr(0, len(tasks) * c["S"] * (ROWS // 2), THREADS):
        down_y_combine(c, tasks, plus(pas, c["tid"]))
    gpu.barrier()


@traced
def down_y_run(c, unit, sl, routed, shared):
    """Unit `unit` of `run_down_y`: the shared expert's units first when wide
    (`shared_down_wide`), else the slots' units first."""
    if const_expr(shared_down_wide(c["rs"])):
        if unit < shared:
            shared_down_unit(c, unit)
        if unit >= shared:
            down_y_unit(c, unit - shared, sl)
    else:
        if unit < routed:
            down_y_unit(c, unit, sl)
        if unit >= routed:
            shared_down_unit(c, unit - routed)


@traced
def down_y_unit(c, unit, sl):
    """Down unit `unit` (slot `unit // down_y_unit_blocks`, a hidden block):
    the slot's MID rows polled into LDS, each wave's tasks, then bf16(v w) to DY.
    vmcnt counts in issue order: the poll's first pass goes before the weight
    loads, and the DY stores after every task's chains."""
    tab, d, a, rs = c["tab"], c["d"], c["args"], c["rs"]
    n_tasks, blocks = down_y_wave_tasks(d), down_y_unit_blocks(d)
    task0 = (unit % blocks * WAVES + c["wave"]) * n_tasks
    if const_expr(rs.multi):
        # past one token tile: pick tile v of its slot (a TILE of picks at most)
        v = unit // blocks
        u = rs.tile_slot(tab, v)
        first = mplan.tile_pick0(rs.slot_first(tab, u), v, rs.tile_first(tab, u))
        count = fx.min(fx.Int32(TILE), rs.slot_first(tab, u + 1) - first)
    else:
        u = unit // blocks
        first = rs.slot_first(tab, u)
        count = rs.slot_first(tab, u + 1) - first
    e = rs.union_expert(tab, c["S"], u)
    nst = d.inter // 128
    block_words = down_scale_words(d)
    tasks = [task0 + j for j in range(n_tasks)]

    def issue():
        svs = [
            scale_block_loads(
                c, a["w2_s"], e * HIDDEN + (task0 + 2 * b) * 16, d.down_scale_cols
            )
            for b in range(n_tasks // 2)
        ]
        avs = [
            fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, t, 0, nst, d.inter_real)
            for t in tasks
        ]
        return svs, avs

    svs, avs = load_mid_rows(c, first, count, between=issue)
    for b in range_constexpr(len(svs)):
        scale_block_store(c, svs[b], sl + b * block_words)
    mids = mid_lds_operands(c, count, nst)
    # every task's chains before any DY store
    accs = [
        down_chains(c, j % 2, sl + j // 2 * block_words, mids, avs[j], down_zero())
        for j in range(n_tasks)
    ]
    for j in range_constexpr(n_tasks):
        down_store_y(c, accs[j], tasks[j], first, count)
    gpu.barrier()


@traced
def load_mid_rows(c, first, count, between=None):
    """The MID rows of picks first .. first + count polled into LDS `dml` /
    `dmsl`, the padding to `inter` zeroed (a zero weight does not mask a NaN).
    `between`: loads issued after the poll's first pass (`Mailbox.poll`)."""
    d, tid = c["d"], c["tid"]
    words, real_words = d.mid_words, d.inter_real // 4
    groups, steps = d.inter // 32, d.inter // 128
    real_groups = d.inter_real // 32
    assert real_words % 2 == 0
    specs, stores = [], []
    units = TILE * real_words // 2
    for i in range_constexpr(-(-units // THREADS)):
        unit = fx.min(tid + THREADS * i, units - 1)
        r, w = unit // (real_words // 2), unit % (real_words // 2) * 2
        row = first + fx.min(r, count - 1)
        specs.append((c["mid"], row * words + w, 2))
        stores.append(
            (
                c["dml"] + (r * lds_row(words) + w),
                (tid + THREADS * i < units) & (r < count),
                None,
            )
        )
    for i in range_constexpr(-(-TILE * groups // THREADS)):
        e = fx.min(tid + THREADS * i, TILE * groups - 1)
        r, p = e // groups, e % groups
        real = p % steps * 4 + p // steps < real_groups
        row = first + fx.min(r, count - 1)
        # a padding group's position polls the row's first code instead
        specs.append((c["mids"], row * groups + real.select(p, 0), 1))
        stores.append(
            (
                c["dmsl"] + (r * lds_row(groups) + p),
                (tid + THREADS * i < TILE * groups) & (r < count),
                real,
            )
        )
    if const_expr(between is not None):
        got, extra = c["poll"](specs, batch=len(specs), between=between)
    else:
        got = c["poll"](specs, batch=len(specs))
    for (at, live, real), v in zip(stores, got):
        if real is None:
            put_lds_live(at, fx.Vector.from_elements(v, fx.Int32), live)
        else:
            put_lds_live(at, real.select(v[0], fx.Int32(0)), live)
    # the words past the real width
    pad = words - real_words
    for i in range_constexpr(-(-TILE * pad // THREADS)):
        e = fx.min(tid + THREADS * i, TILE * pad - 1)
        at = c["dml"] + (e // pad * lds_row(words) + real_words + e % pad)
        put_lds_live(at, fx.Int32(0), tid + THREADS * i < TILE * pad)
    gpu.barrier()
    if const_expr(between is not None):
        return extra


def mid_lds_operands(c, count, nst):
    """`mid_operands`' B operands from the picks in LDS (`load_mid_rows`)."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = fx.min(lane % 16, count - 1)
    words = fresh(row * lds_row(d.mid_words) + j * 4)
    vec4 = fx.Vector.make_type(4, fx.Int32)
    bvs = [
        fp8_operand(
            [
                fx.ptr_load(c["dml"] + (words + (st * 32 + 16 * h)), result_type=vec4)
                for h in range(2)
            ]
        )
        for st in range(nst)
    ]
    codes = row * lds_row(d.inter // 32) + j * (d.inter // 128)
    sbs = [fx.Int32(fx.ptr_load(c["dmsl"] + (codes + st))) for st in range(nst)]
    return bvs, sbs


@traced
def down_store_y(c, accs, task, first, count):
    """Each of picks first .. first + count's contribution bf16(v w) to rows
    16 task .. of DY, as tagged pairs (`down_y_combine` polls them)."""
    lane, tab, s, rs = c["lane"], c["tab"], c["S"], c["rs"]
    jj = lane % 16
    col = fx.min(jj, count - 1)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = rs.pick_at(tab, first + col)
    w = rs.route_w(tab, s, pick // rs.topk, pick % rs.topk)
    # rows r .. r + 3 (r = 4 (lane // 16)): two words, one 16-byte put
    words = [bf16_pair(acc[q] * w, acc[q + 1] * w).bitcast(fx.Int32) for q in (0, 2)]
    if jj < count:
        at = pick * (HIDDEN // 2) + (task * ROWS + 4 * (lane // 16)) // 2
        c["put_words"](c["dy"], at, words)


@traced
def shared_down_unit(c, k):
    """The shared expert's down tasks `shared_down_tasks` k .. for every token,
    bf16 -> SDO as tagged pairs. The SDO stores are held to the unit's end, so
    no weight wait waits for their acks (vmcnt counts in issue order)."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    a = c["args"]
    per = shared_down_tasks(c["rs"])
    tasks = [k * per + j for j in range(per)]
    ahead = min(per, SHARED_DOWN_AHEAD) if shared_down_wide(c["rs"]) else per

    def loads(task):
        return gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)

    shops = [loads(tasks[j]) for j in range(ahead)]
    rp, tl = tid % (ROWS // 2), tid // (ROWS // 2)
    held = []
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(len(tasks)):
            if const_expr(j + ahead < len(tasks)):
                shops.append(loads(tasks[j + ahead]))
            gemv_fp8_mfmas(
                c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
            )
            gpu.barrier()
            word = fx.Int32(0)
            if tid < ROWS * nn // 2:
                vs = [bf16_round(row_sum(red, 2 * rp + h, tl)) for h in range(2)]
                word = bf16_pair(vs[0], vs[1]).bitcast(fx.Int32)
            held.append((j, t0, nn, word))
            gpu.barrier()
    for j, t0, nn, word in held:
        if tid < ROWS * nn // 2:
            # pair (element `(task s + t) ROWS + 2 rp`) // 2
            at = (tasks[j] * s + plus(t0, tl)) * (ROWS // 2) + rp
            c["put_words"](c["sdo"], at, [word])


@traced
def down_y_combine(c, tasks, idx):
    """`run_down_y`'s combine, pair `idx`: DY summed in top-k order with a bf16
    rounding at every add, then SDO, pushed to every rank (`down_combine`'s
    arithmetic)."""
    s = c["S"]
    topk = c["rs"].topk
    per_task = s * (ROWS // 2)
    if idx < len(tasks) * per_task:
        j = idx // per_task
        rem = idx % per_task
        t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
        task = tasks[0]
        live = j == 0
        if const_expr(len(tasks) > 1):
            task = (j == 0).select(tasks[0], tasks[1])
            live = (j == 0) | c["second_live"]
        col = task * ROWS + 2 * rp
        got = c["poll"](
            [
                (c["dy"], (t * topk + k) * (HIDDEN // 2) + col // 2, 1)
                for k in range(topk)
            ]
            + [(c["sdo"], ((task * s + t) * ROWS + 2 * rp) // 2, 1)]
        )
        r0, r1 = fx.Float32(0.0), fx.Float32(0.0)
        for k in range_constexpr(topk):
            r0 = bf16_round(r0 + bf_lo(got[k][0]))
            r1 = bf16_round(r1 + bf_hi(got[k][0]))
        v0 = bf16_round(r0 + bf_lo(got[topk][0]))
        v1 = bf16_round(r1 + bf_hi(got[topk][0]))
        down_push(c, t, col, v0, v1, live)


# ---------------------------------------------------------------- loaders


@traced
def load_smid_tile(c, t0, n, groups):
    """The shared expert's MXFP8 intermediate of tokens t0 .. t0 + n (SMQ /
    SMC, `smid_quant`) into LDS `shared_xl` / `shared_xsl` rows 0 .., by every
    thread."""
    tid, words = c["tid"], c["d"].sh_inter // 4
    poll_copy(
        c,
        tid,
        THREADS,
        [
            (c["smq"], lambda u: plus(t0 * words, u), n * words, c["shared_xl"], words),
            (
                c["smc"],
                lambda u: plus(t0 * groups, u),
                n * groups,
                c["shared_xsl"],
                groups,
            ),
        ],
    )
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@traced
def stage_reduce(c, task):
    """Columns RED_COLS (32) task ..: the TP ranks' partials, summed in fp32 in
    rank order 0 .. tp - 1 on every rank (`sum_partials`) -> bf16 -> `out`."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@traced
def reduce_pair(c, task, idx):
    """Thread `idx`'s column pair of token idx / 64."""
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    if idx < s * RED_COLS // 2:
        tuned = c["rs"].tuned
        t = udiv(idx, RED_COLS // 2, tuned)
        col = task * RED_COLS + 2 * umod(idx, RED_COLS // 2, tuned)
        own = preg(c["sym"], c["ffn_off"], "ffn")
        if const_expr(c["rs"].fast):
            # the FFN region by down task (`task_pair`)
            q = umod(idx, RED_COLS // 2, tuned)
            dt = task * (RED_COLS // ROWS) + udiv(q, ROWS // 2, tuned)
            rp = umod(q, ROWS // 2, tuned)
            acc0, acc1 = sum_partials(
                c["poll"], own, lambda src: task_pair(src, dt, t, s, rp), tp
            )
        else:
            acc0, acc1 = sum_partials(
                c["poll"], own, lambda src: region_pair(src, t, s, col), tp
            )
        bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
        bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


def moe_smem(s, rs, timeline):
    """The MoE stages' LDS (`timeline`: with its own stamp record)."""

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        # The 16 rows of each token of one token tile: the shared stage's
        # silu x up (``smid_quant``) and the combine's sums (``down_combine``).
        # gfx942 sizes it for one tile, which is all a stage uses. Sized for
        # every token, the gfx942 kernels need more than 64 KB of LDS at 42
        # rows.
        pair: fx.Array[fx.Float32, ROWS * (tile_rows(s) if GFX942 else s), 16]
        # one stage's buffers at a time (``stage_lds``)
        stage: fx.Array[fx.Int32, sum(stage_lds(s, rs)["words"].values()), 16]
        tls: fx.Array[fx.Int64, TL_POINTS if timeline else 1, 16]

    return Smem


def down_pipe(rs) -> bool:
    """Whether a `DOWN_PIPE_N` CTA's rounds run `down_rounds_pipe`."""
    return rs.tuned and rs.picks > DOWN_PIPE_PICKS


def pipe_mids_words(rs, p):
    """`down_rounds_pipe`'s MIDS block of `p` picks: a word a code
    (`mid_code_index`)."""
    d = rs.dims
    return -(-p * (d.inter // 32) // 4) * 4


def stage_lds(s, rs):
    """Word offsets into `Smem.stage` of the buffers only one stage reads: the
    shared stage's MXFP8 x tile; the waves' scale blocks (`wsl`, the ug and
    down stages'), then the ug stage's routed MXFP8 x tile, or the down stage's
    token tile of the shared expert's MXFP8 intermediate (`load_smid_tile`),
    each down task's routed contributions (`contrib_store`, or
    `contrib_store_942` on gfx942) and its shared
    expert rows (`down_shared`). A barrier ends every stage."""
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    # gfx942 loads the routed weights' scale codes straight into registers.
    wsl = 0 if GFX942 else WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    # Two down tasks' at most. A pick's 16 rows take 16 f32 words, or 8 words
    # of bf16 pairs on gfx942 (``contrib_store_942``).
    contrib = 2 * rs.picks * (8 if GFX942 else 16)
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "shared_xl": wsl,
        "shared_xsl": wsl + shared_xl,
        "contrib": wsl + shared_xl + shared_xsl,
        "sdl": wsl + shared_xl + shared_xsl + contrib,
    }
    words = {
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": wsl + shared_xl + shared_xsl + contrib + 2 * s * ROWS,
    }
    if rs.spread:
        # the spread ug's zero B operand words past the x tile (`ug_zero_b`)
        offsets["ugz"] = words["ug"]
        words["ug"] += UGZ_WORDS
    if rs.fast:
        # the fast down's code factors (`down_fc_store`), 16-byte aligned
        offsets["fcl"] = -(-words["down"] // 4) * 4
        words["down"] = offsets["fcl"] + WAVES * down_fc_words(d)
    if rs.down_y:
        # down by queue units: scale blocks, shared tile, a slot's MID rows
        dml = TILE * lds_row(d.mid_words)
        dmsl = TILE * lds_row(d.inter // 32)
        base = wsl + shared_xl + shared_xsl
        offsets.update(dml=base, dmsl=base + dml)
        words["down"] = base + dml + dmsl
        return {"offsets": offsets, "words": {"all": max(words.values())}}
    if not rs.tuned:
        return {"offsets": offsets, "words": {"all": max(words.values())}}
    # tuned, the down stage: the contributions and shared rows, then the shared
    # intermediate tile, whose words a pipelined round's MID block takes over
    # past it (``down_rounds_pipe``): as many picks as fit the other stages'
    sdl = wsl + contrib
    sh0 = -(-(sdl + 2 * s * ROWS) // 32) * 32
    picks = 0
    while (
        down_pipe(rs)
        and (picks + 1) * d.mid_words + pipe_mids_words(rs, picks + 1)
        <= wsl + x8 + groups - sh0
    ):
        picks += 1
    mid = picks * d.mid_words
    offsets.update(contrib=wsl, sdl=sdl, shared_xl=sh0, shared_xsl=sh0 + shared_xl)
    offsets.update(dmid=sh0, dmids=sh0 + mid)
    down = sh0 + max(shared_xl + shared_xsl, mid + pipe_mids_words(rs, picks))
    words["down"] = down
    return {
        "offsets": offsets,
        "words": {"all": max(words.values())},
        "pipe_picks": picks,
    }


def moe_context(s, rs, lds, mb, bases, layout, scratch, args, rank, sym):
    """The MoE stages' context: LDS, mailbox, scratch regions, arguments. Its lane
    math starts from a `fresh` thread id: in K2 it is not the attention and
    seam stages', held from theirs on."""
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "tag": mb.tag,
        # the mailbox pairs' tag: layer.py re-points "tag" at a counter slot
        "mb_tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "ffn_off": ffn_offset(s, rs.tp),
        "rs": rs,
        "d": rs.dims,
        "args": args,
        # x (``ffn_normed``) before this launch: plain loads, no readiness wait
        "x_cm": 0,
        "x_ready": False,
        "push_bases": None,
    }
    for name, off in stage_lds(s, rs)["offsets"].items():
        c[name] = lds.stage.ptr + off
    c["pipe_picks"] = stage_lds(s, rs).get("pipe_picks", 0)
    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


def core_task(c, bid, base):
    """`first_task` of a stage whose task table is the first BLOCKS CTAs': a
    CTA past them (a launch of more, `RouteShape.ctas`) runs none."""
    ft = first_task(bid, base)
    if const_expr(c["rs"].ctas == BLOCKS):
        return ft
    return (bid < BLOCKS).select(ft, fx.Int32(1 << 20))


def launch_task(bid, base, ctas):
    """`first_task` over a launch of `ctas` CTAs: CTA `bid`'s first task of
    a stage placed from CTA `base`, then every ctas-th."""
    return (bid - base % ctas + ctas) % ctas


@traced
def run_moe(c, key, bid, tls, tl0):
    """The MoE stages, in order; `timeline` stamps from point `tl0` + 1.
    `c["tl_mark"]`, when set, stores a stamp at a point of the launch's own
    timeline record instead (K2's, `layer.run_ffn`)."""
    s, tid = key.tokens, c["tid"]
    mark = c.get("tl_mark")
    early = None
    timeline = key.timeline or mark is not None
    ug_in_point = tl0 + 1 + len(TL_STAGES)

    def ug_mark(step):
        # step 0: wave 0's GEMV done, step 1: every wave's GEMV done.
        if step == 0:
            mark(ug_in_point + 1)
            mark(ug_in_point + 4, core_clock=True)
        else:
            mark(ug_in_point + 2)

    c["ug_mark"] = None if mark is None else ug_mark

    def stamp(on, tls, tid, k):
        if const_expr(mark is not None):
            mark(k)
        else:
            stamp_lds(on, tls, tid, k)

    router_tasks = c["rs"].router_tasks
    route0, shared0 = c["rs"].route0, c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    ug_tasks = c["rs"].max_u * c["rs"].ug_parts
    ctas = c["rs"].ctas
    # K2's sq seam: the norm CTAs ran the xq (``layer.norm_k2``)
    xq_fused = c.get("xq_fused", False)
    if const_expr(not xq_fused):
        for t in range(core_task(c, bid, XQ0), s, BLOCKS):
            await_x(c, [t])
            stage_xq(c, t)
            publish(c["put"], c["x8rdy"], t, 1, tid == 0)
    stamp(timeline, tls, tid, tl0 + 1)
    multi = len(token_tiles(s)) > 1
    # tuned, and K2's tuned FFN seam on gfx942 (``router_early``): the gate
    # weights in flight before x's wait (the same operands, so the same sums)
    early_w = key.tuned or c.get("router_early", False)
    sq = c.get("nsq")
    if const_expr(sq is not None):
        # (``stage_router_sq``) a task at most a CTA, on CTAs of their own
        # (task q: tile q // 4, part q % 4); a CTA's x poll waits behind its
        # gate weights' loads (in order), the tile's 40 KB
        nq = router_sq_tasks(c)
        first = router_sq_task(bid, nq, s, ctas, c["rs_owners"])
        if first < nq:
            # (``router_sq_early``) the weights issued by the caller
            wvs, nwv = router_sq_unflat(c["router_wf"])
            stage_router_sq(c, first, wvs, nwv)
    else:
        for task in range(core_task(c, bid, c["rs"].router0), router_tasks, BLOCKS):
            wvs = router_task_weights(c, task) if early_w else None
            await_x(c, list(range(s)))
            stage_router(c, task, wvs)
    stamp(timeline, tls, tid, tl0 + 2)
    if const_expr(sq is not None):
        # the first owners' CTAs: their sums long done by the logits
        assert s <= c["rs_owners"]
        route_first = (bid >= BLOCKS).select(bid - BLOCKS, fx.Int32(1 << 20))
    else:
        route_first = core_task(c, bid, route0)
    route = stage_route_fast if c["rs"].fast else stage_route
    for t in range(route_first, s, BLOCKS):
        route(c, t)
    after_route = c.get("after_route")
    if const_expr(after_route is not None):
        # the caller's work nothing in this launch waits on: on the route
        # CTAs, past the route, not in front of it
        for t in range(route_first, s, BLOCKS):
            after_route(t)
    stamp(timeline, tls, tid, tl0 + 3)
    c["xl"], c["xsl"] = c["x8l"], c["x8sl"]
    # a CTA's one shared unit (task, token tile) at most: straight-line code,
    # whose tile loads LLVM does not hoist into one live set as it would out of
    # a task loop (spills). A task's tiles in series on one CTA put three tiles'
    # latency on the path down waits on (the weights read again a tile: L2 hits)
    assert c["rs"].shared_units <= BLOCKS
    unit = core_task(c, bid, shared0)
    if unit < c["rs"].shared_units:
        # the gate weights in flight before x's wait
        a = c["args"]
        gops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, unit % shared_tasks, row_major=True
        )
        # tuned past one tile, or the spread ug: the up rows' too (the HBM
        # latencies overlapped)
        uops = None
        if const_expr((key.tuned and multi) or c["rs"].spread):
            up = shared_tasks + unit % shared_tasks
            uops = gemv_fp8_loads(c, a["sgu"], a["sgu_s"], HIDDEN, up, row_major=True)
        if const_expr(not multi):
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
            stage_shared(c, unit, gops, 0, s, uops)
        else:
            t0 = unit // shared_tasks * TILE
            n = fx.min(fx.Int32(TILE), s - t0)
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: t0 + j, n)
            stage_shared(c, unit % shared_tasks, gops, t0, n, uops)
    stamp(timeline, tls, tid, tl0 + 4)
    c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
    if const_expr(multi):
        # past one token tile a task gathers its pick tile's rows itself. The
        # first round placed (the shared units' CTAs take its last tasks); the
        # rest, past a round, from the queue: a CTA a shared or router task
        # delayed takes fewer of them
        load_route(c, c["tab"])
        n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
        ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
        task = launch_task(bid, c["rs"].ug0, ctas)
        while task < ug_total:
            task = stage_ug_tile(c, task, ug_total)
    elif const_expr(c["rs"].spread):
        c["ug_slices"] = UG_QUARTERS
        early = stage_ug_spread(c, bid, mark, ug_in_point)
    else:
        # one token tile: every task placed (its x in LDS once a CTA)
        loaded = fx.Int32(0)
        for task in range(launch_task(bid, c["rs"].ug0, ctas), ug_tasks, ctas):
            if loaded == 0:
                # X8R (ready long before the routing) first: after the routing
                # lands only its own poll remains
                load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s)
                load_route(c, c["tab"])
                if const_expr(mark is not None):
                    mark(ug_in_point)
                    mark(ug_in_point + 3, core_clock=True)
            loaded = fx.Int32(1)
            stage_ug(c, task)
    stamp(timeline, tls, tid, tl0 + 5)
    assert ctas < DOWN_TASKS <= 2 * ctas
    # the route table is in LDS already past one token tile (every CTA loads it
    # for the ug queue) or when every CTA ran an ug iteration (more ug task
    # slots than CTAs), whose first loads it; else load it
    if const_expr(not multi and not c["rs"].spread and ug_tasks <= ctas):
        load_route(c, c["tab"])
    # every CTA its tile; the first DOWN_TASKS - BLOCKS to get here an extra
    # one too: the CTAs whose ug ended first (by bid, those ending last held
    # two tiles and ended the stage)
    down_task = launch_task(bid, DOWN0, ctas)
    rounds, xt = down_plan_942(c["rs"])
    if const_expr(c["rs"].down_y):
        rank, unit0 = take_down_rank_unit(c)
        has_second = rank < DOWN_TASKS - BLOCKS
        cy = dict(c)
        cy["second_live"] = has_second
        run_down_y(cy, [down_task, has_second.select(BLOCKS + rank, down_task)], unit0)
    elif const_expr(rounds > 0):
        # gfx942 TP8, one token tile: the extra tiles' units run on every CTA
        # (`down_rounds_942`); extra tile x gathered and combined by the CTA
        # of shared unit x, which reaches the down stage first (its ug ends
        # with the split columns' fix-ups): no arrival count
        x = launch_task(bid, c["rs"].shared0, ctas)
        if x < xt:
            stage_down(c, [down_task, ctas + x], early=early)
        else:
            stage_down(c, [down_task], early=early)
    else:
        rank = take_down_rank(c)
        dsh = rank if key.tuned else None
        if const_expr(key.tuned):
            # the two-task CTAs' shared rows offloaded (``dsh_offload``)
            dsh_offload(c, down_task, rank)
        if rank < DOWN_TASKS - ctas:
            stage_down(c, [down_task, ctas + rank], dsh)
        else:
            stage_down(c, [down_task], dsh)
    stamp(timeline, tls, tid, tl0 + 6)
    # (`down_tail_942`) each CTA reduced its own tasks in the down stage
    if const_expr(not c.get("skip_reduce", False) and not rounds):
        for task in range(core_task(c, bid, RED0), RED_TASKS, BLOCKS):
            stage_reduce(c, task)
    stamp(timeline, tls, tid, tl0 + 7)


def await_x(c, tokens):
    """In a launch that also writes x (K2: the FFN seam's norm): tokens' rows
    ready."""
    if const_expr(c["x_ready"]):
        c["poll"]([(c["xrdy"], t, 1) for t in tokens])


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in `ARGS` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
