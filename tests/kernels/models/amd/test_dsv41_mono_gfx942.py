# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx942 parts of the DeepSeek-V4.1 mono decode kernels
(vllm/models/deepseek_v41/amd/mono) on the GPU.

  key lists  keylist.launch, which writes K2's key lists on an index layer,
             against a reference built in torch from its documented format.
  entry seam AITER's delayed seam on the expanded residual, which the first
             layer uses with the mono layers on, against vLLM's torch seam
             on the folded weight.
  GEMV       the attention GEMV core (attention/gemv.py) and the MoE side's
             FP8 GEMV (stages/gemv.py) on the gfx942 weight copy
             (weights942.dense_copy), against a float64 product.
  MoE        the FNUZ conversion helpers, the bf16 MFMA built from two
             MFMAs, the routed experts' up/gate GEMV and their down
             projection on the gfx942 copy, against float64 references.

The test kernels call the same device functions as K1 and K2, one function
at a time, on random inputs of the model's shapes.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


if not _on_gfx942():
    pytest.skip("the gfx942 mono kernels need a gfx942 GPU", allow_module_level=True)

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from aiter.ops.flydsl.kernels import buffer_ops as bo  # noqa: E402
from flydsl.expr import const_expr, gpu, range_constexpr  # noqa: E402
from flydsl.expr.typing import Int64, T  # noqa: E402

from vllm.models.deepseek_v41.amd.mono.attention import gemv as G  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.attention.device import (  # noqa: E402
    THREADS,
    WAVES,
    fp8x8_bf16,
    rsrc,
)
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (  # noqa: E402
    FOLD_MANT,
    FOLD_T1,
    fold_tables,
    fp4x8_fnuz,
    fp4x8_lut,
    mfma_bf16_k32,
    ocp_to_fnuz,
)
from vllm.models.deepseek_v41.amd.mono.stages import gemv as SG  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.stages import moe as M  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.weights942 import (  # noqa: E402
    EVEN_ODD,
    FOLD_RANGE,
    codes_tile_rounds,
    dense_copy,
    fold_copy,
    fp4_drop_negative_zero_,
    fp4_fold_encode,
    fp4_tile_major,
)

HIDDEN = 5120
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float64,
)


def _ld(ptr, i, n=1):
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _st(v, ptr, i):
    bo.buffer_store(v, rsrc(ptr), i)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.double() - ref).abs().max().item() / ref.abs().max().item()


# Key lists


def _keylist_reference(slot, pos, swa_idx, swa_lens, t2r, ratio, topk, bt, cb):
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, TOPK

    S = slot.shape[0]
    kt = torch.full((S, KEYS), -1, dtype=torch.int64)
    klen = torch.zeros(2 * S, dtype=torch.int32)
    for t in range(S):
        live = int(slot[t]) >= 0
        nswa = int(swa_lens[t]) if live else 0
        ntopk = min((int(pos[t]) + 1) // ratio, TOPK) if live and ratio else 0
        for k in range(ntopk):
            local = int(topk[t, k])
            if local >= 0:
                # The kernel sets bit 31 of the int32 slot. For a slot below
                # 2^31 that is the slot minus 2^31.
                blk = int(bt[int(t2r[t]), local // cb])
                kt[t, k] = blk * cb + local % cb - (1 << 31)
        kt[t, ntopk : ntopk + nswa] = swa_idx[t, 0, :nswa].long()
        klen[t], klen[S + t] = ntopk + nswa, ntopk
    return kt.to(torch.int32).view(-1), klen


@pytest.mark.parametrize("ratio", [0, 1, 2, 4])
def test_keylist_matches_torch_reference(ratio):
    from vllm.models.deepseek_v41.amd.mono import keylist
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, TOPK, WINDOW

    g = torch.Generator().manual_seed(ratio)
    S, reqs, cb, blocks = 6, 2, 64, 3000
    # Short and long positions, and a padded token with slot -1.
    pos = torch.tensor([3, 40, 700, 131071, 131072, 2047], dtype=torch.int64)
    slot = torch.randint(0, 1 << 30, (S,), generator=g, dtype=torch.int64)
    slot[2] = -1
    swa_lens = torch.minimum(pos + 1, torch.tensor(WINDOW)).to(torch.int32)
    swa_idx = torch.randint(0, 1 << 24, (S, 1, WINDOW), generator=g, dtype=torch.int32)
    t2r = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32)
    topk = torch.full((S, TOPK), -1, dtype=torch.int32)
    for t in range(S):
        n = min((int(pos[t]) + 1) // max(ratio, 1), TOPK)
        topk[t, :n] = torch.randperm(max(n, (int(pos[t]) + 1) // max(ratio, 1)))[:n]
    topk[4, 10:20] = -1
    bt = torch.randint(0, 1 << 20, (reqs, blocks), generator=g, dtype=torch.int32)
    kt = torch.full((S * KEYS,), -7, dtype=torch.int32, device="cuda")
    klen = torch.full((2 * S,), -7, dtype=torch.int32, device="cuda")
    keylist.launch(
        kt,
        klen,
        slot.cuda(),
        pos.cuda(),
        swa_idx.cuda(),
        swa_lens.cuda(),
        t2r.cuda(),
        ratio,
        topk.cuda() if ratio else None,
        bt.cuda() if ratio else None,
        cb,
    )
    torch.accelerator.synchronize()
    ref_kt, ref_klen = _keylist_reference(
        slot, pos, swa_idx, swa_lens, t2r, ratio, topk, bt, cb
    )
    assert torch.equal(klen.cpu(), ref_klen)
    assert torch.equal(kt.cpu(), ref_kt)


# Entry seam


def test_entry_seam_matches_torch():
    """VLLM projects the first layer's 2-D embedding x with the sum of
    hc_attn_fn over the hc copies. With the mono layers on, the seam projects
    the expanded residual (hc equal copies of x) with hc_attn_fn itself. The
    two are the same sum with the products added in another order, and the
    layer input is the same bit for bit."""
    from vllm.model_executor.kernels.mhc.aiter import mhc_pre_delayed_aiter
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch

    hc, iters = 4, 20
    torch.manual_seed(0)
    hc3 = hc * (2 + hc)
    fn = torch.randn(hc3, hc * HIDDEN, device="cuda") * 0.02
    scale = torch.tensor([0.5, 0.7, 0.9], device="cuda")
    base = torch.randn(hc3, device="cuda") * 0.1
    x = (torch.randn(6, HIDDEN, device="cuda") * 3).to(torch.bfloat16)
    residual = x.unsqueeze(1).expand(-1, hc, -1).contiguous()
    folded = fn.view(hc3, hc, HIDDEN).sum(dim=1)
    eps = (1e-6, 1e-6, 1e-6)
    ref = mhc_pre_delayed_torch(
        residual, folded, scale, base, *eps, 2.0, iters, pre_mix=None, x=x
    )
    new = mhc_pre_delayed_aiter(
        residual, fn, scale, base, *eps, 2.0, iters, pre_mix=None
    )
    names = ("post_mix", "comb_mix", "layer_input", "next_pre_mix")
    for name, a, b in zip(names, ref, new):
        a, b = a.float().reshape(-1), b.float().reshape(-1)
        if name == "layer_input":
            assert torch.equal(a, b), name
        else:
            assert _rel_err(b, a.double()) < 1e-4, name


# GEMV


def _build_gemv(n, k, s, stage, fast=False):
    """`fast`: the attention GEMV as the gfx942 fast build issues it (the
    scale words in VGPRs, a step's LDS operands read a step ahead)."""
    tail = SG.lds_tail(k) + 8

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        xl: fx.Array[fx.Int32, s * G.lds_row(k // 4) + tail, 16]
        xsl: fx.Array[fx.Int32, s * G.lds_row(k // 32) + tail, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_gemv942_{n}_{k}_{s}_{int(stage)}_{int(fast)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(w: Int64, ws: Int64, x8: Int64, x8s: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        c = {"tid": tid, "lane": tid % 64, "wave": tid // 64, "S": s}
        if const_expr(stage):
            ops = SG.gemv_fp8_loads(c, w, ws, k, bid, row_major=True)
        else:
            ops = G.gemv_loads(c, w, ws, k, bid * 16, vscale=fast)
        # A plain copy of the rows into LDS, a dword a thread a round.
        for src, dst, width in ((x8, lds.xl.ptr, k // 4), (x8s, lds.xsl.ptr, k // 32)):
            for i in range_constexpr(-(-s * width // THREADS)):
                u = tid + THREADS * i
                if u < s * width:
                    v = fx.Int32(bo.buffer_load(rsrc(src), u, vec_width=1, dtype=T.i32))
                    fx.ptr_store(v, dst + (u // width * G.lds_row(width) + u % width))
        gpu.barrier()
        if const_expr(stage):
            SG.gemv_fp8_mfmas(c, k, lds.xl.ptr, lds.xsl.ptr, lds.red.ptr, ops, rows=s)
        else:
            G.gemv_mfmas(
                c, k, lds.xl.ptr, lds.xsl.ptr, lds.red.ptr, ops, rows=s, prefetch=fast
            )
        gpu.barrier()
        if tid < 16 * s:
            r = tid % 16
            t = tid // 16
            _st(G.row_sum(lds.red.ptr, r, t), out, t * n + bid * 16 + r)

    @flyc.jit
    def launch(
        w: Int64,
        ws: Int64,
        x8: Int64,
        x8s: Int64,
        out: Int64,
    ):
        kern(w, ws, x8, x8s, out).launch(grid=(n // 16,), block=(THREADS,))

    return launch


def _fnuz_rows(x, q_order):
    """Activations [S, K] as the gfx942 kernels quantize them: FNUZ e4m3
    bytes with maximum 224 and an int32 code a group of 32, optionally with
    each 8-byte chunk in even / odd order. Also returns the float64 values."""
    s, k = x.shape
    amax = x.view(s, k // 32, 32).abs().amax(dim=2).clamp_min(1e-30)
    code = (torch.ceil(torch.log2(amax / 224.0)) + 127).clamp(1, 254)
    mul = torch.exp2(code - 127).repeat_interleave(32, 1)
    q = (x / mul).clamp(-224, 224).to(torch.float8_e4m3fnuz)
    b = q.view(torch.uint8)
    if q_order:
        b = b.view(s, k // 8, 8)[..., EVEN_ODD].reshape(s, k)
    return b.contiguous(), code.to(torch.int32), q.double() * mul.double()


@pytest.mark.parametrize(
    ("stage", "fast"),
    [(False, False), (True, False), (False, True)],
    ids=["attention", "moe_side", "attention_fast"],
)
def test_gemv_matches_float64(stage, fast):
    """`attention_fast`: the options of the gfx942 fast build's attention
    GEMVs, whose sums are the plain call's bit for bit."""
    n, k, s = 64, 1280, 6
    torch.manual_seed(0)
    # Weights with a different magnitude a block, and values that quantize
    # to -0, which the gfx942 copy must turn into +0.
    w = torch.randn(n, k, device="cuda") * torch.exp2(
        torch.randint(-6, 3, (n // 32, k // 32), device="cuda").float()
    ).repeat_interleave(32, 0).repeat_interleave(32, 1)
    w[:, ::7] = -1e-9
    blk = w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)).clamp_min(1e-30)
    code = (torch.ceil(torch.log2(blk / 448.0)) + 127).clamp(1, 254)
    mul = torch.exp2(code - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    w8 = (w / mul).clamp(-448, 448).to(torch.float8_e4m3fn)
    wdeq = w8.double() * mul.double()
    x = torch.randn(s, k, device="cuda") * 3
    x[:, 5] = 400.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=False)
    wc, wcc = dense_copy(w8.view(torch.uint8), code.to(torch.uint8))
    outs = []
    for variant in sorted({False, fast}):
        out = torch.zeros(s, n, device="cuda", dtype=torch.float32)
        _build_gemv(n, k, s, stage, variant)(
            wc.data_ptr(),
            wcc.data_ptr(),
            x8.data_ptr(),
            xcode.data_ptr(),
            out.data_ptr(),
        )
        torch.accelerator.synchronize()
        outs.append(out)
    assert not torch.isnan(out).any()
    assert _rel_err(out, xdeq @ wdeq.t()) < 1e-5
    assert torch.equal(out, outs[0])


# MoE


def _build_helpers():
    @flyc.kernel(name="test_helpers942", known_block_size=[64, 1, 1])
    def kern(fp8: Int64, ocp: Int64, fp4: Int64, ab: Int64, out: Int64):
        lane = fx.thread_idx.x
        # fp8x8_bf16: 2 FNUZ words and a power-of-two scale (2^(lane % 8 - 3)).
        scale = ((lane % 8 + 124) << 23).bitcast(fx.Float32)
        w = _ld(fp8, 2 * lane, 2)
        _st(fp8x8_bf16(w[0], w[1], scale), out, 4 * lane)
        _st(ocp_to_fnuz(_ld(ocp, lane)), out, 256 + lane)
        even, odd = fp4x8_fnuz(_ld(fp4, lane))
        _st(fx.Vector.from_elements([even, odd], fx.Int32), out, 320 + 2 * lane)
        # Lane l holds A row l % 16 and B column l % 16, K 8 (l / 16) to
        # 8 (l / 16) + 7, as 4 dwords of bf16 pairs each.
        a = _ld(ab, 4 * lane, 4).bitcast(fx.BFloat16)
        b = _ld(ab, 256 + 4 * lane, 4).bitcast(fx.BFloat16)
        cc = mfma_bf16_k32(a, b, fx.Vector.filled(4, 0.0, fx.Float32))
        _st(cc.bitcast(fx.Int32), out, 448 + 4 * lane)

    @flyc.jit
    def launch(
        fp8: Int64,
        ocp: Int64,
        fp4: Int64,
        ab: Int64,
        out: Int64,
    ):
        kern(fp8, ocp, fp4, ab, out).launch(grid=(1,), block=(64,))

    return launch


def test_gfx942_conversion_helpers():
    g = torch.Generator(device="cuda").manual_seed(1)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    fnuz = torch.randint(0, 256, (64 * 8,), **u8)
    fnuz[fnuz == 0x80] = 0  # 0x80 is the FNUZ NaN, which a record never holds.
    ocp = torch.randint(0, 256, (64 * 4,), **u8)
    ocp[(ocp & 0x7F) == 0x7F] = 0  # These are the OCP NaN codes.
    ocp[:8] = 0x80  # These are -0.
    fp4 = torch.randint(0, 256, (64 * 4,), **u8)
    fp4_drop_negative_zero_(fp4)
    a = torch.randn(16, 32, device="cuda").bfloat16()
    b = torch.randn(16, 32, device="cuda").bfloat16()
    a_l = a.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    b_l = b.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    ab = torch.cat([a_l.reshape(-1), b_l.reshape(-1)]).contiguous()
    out = torch.zeros(448 + 256, device="cuda", dtype=torch.int32)
    _build_helpers()(
        fnuz.data_ptr(),
        ocp.data_ptr(),
        fp4.data_ptr(),
        ab.data_ptr(),
        out.data_ptr(),
    )
    torch.accelerator.synchronize()
    lanes = torch.arange(64, device="cuda")
    scale = torch.exp2((lanes % 8 - 3).double()).repeat_interleave(8)
    ref = fnuz.view(torch.float8_e4m3fnuz).double() * scale
    assert torch.equal(out[:256].view(torch.bfloat16).double(), ref), "fp8x8_bf16"
    # An FNUZ byte is half the OCP value of the same bits.
    got = out[256:320].contiguous().view(torch.uint8).view(torch.float8_e4m3fnuz)
    ref = ocp.view(torch.float8_e4m3fn).double()
    assert torch.equal(got.double() * 2, ref), "ocp_to_fnuz"
    # 2^7 times the FNUZ bytes are the e2m1 values, the even K first.
    got = out[320:448].contiguous().view(torch.uint8).view(64, 8)
    nib = torch.stack([fp4 & 0xF, fp4 >> 4], dim=1).view(64, 8).long()
    ref = E2M1.cuda()[nib][:, EVEN_ODD]
    assert torch.equal(got.view(torch.float8_e4m3fnuz).double() * 128, ref), "fp4"
    # Lane l holds C rows 4 (l / 16) to 4 (l / 16) + 3 of column l % 16.
    cc = out[448:].view(torch.float32).view(4, 16, 4)
    got = cc.permute(0, 2, 1).reshape(16, 16).double()
    err = (got - a.double() @ b.double().t()).abs().max().item()
    assert err < 1e-4, "mfma_bf16_k32"


def _build_fold_helpers():
    @flyc.kernel(name="test_fold942", known_block_size=[64, 1, 1])
    def kern(enc: Int64, codes: Int64, bases: Int64, out: Int64):
        lane = fx.thread_idx.x
        w = _ld(enc, lane)
        cw = [_ld(codes, 2 * lane), _ld(codes, 2 * lane + 1)]
        # the tables of a row with this base, as ug_gemv_fold_942 sets them up
        t1 = fx.Int32(FOLD_T1) - _ld(bases, lane) * 0x08080808
        for b in range_constexpr(8):
            t0d, t1d = fold_tables(cw, b, t1, fx.Int32(FOLD_MANT))
            lo, hi = fp4x8_lut(w, t0d, t1d)
            _st(fx.Vector.from_elements([lo, hi], fx.Int32), out, (8 * lane + b) * 2)

    @flyc.jit
    def launch(enc: Int64, codes: Int64, bases: Int64, out: Int64):
        kern(enc, codes, bases, out).launch(grid=(1,), block=(64,))

    return launch


def test_fold_encoding_converts_to_scaled_fnuz():
    """A fold-encoded w13 dword (weights942.fp4_fold_encode) through the
    tables of a K block whose E8M0 code is d = 0 .. FOLD_RANGE above its
    row's base (fold_tables, fp4x8_lut): FNUZ bytes that are the e2m1 values
    times 2^(d - 6) exactly, the even K first."""
    g = torch.Generator(device="cuda").manual_seed(6)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    fp4 = torch.randint(0, 256, (64, 4), **u8)
    fp4_drop_negative_zero_(fp4)
    d = torch.randint(0, FOLD_RANGE + 1, (64, 8), **u8)
    d[0, 0], d[0, 1] = 0, FOLD_RANGE
    base = torch.randint(100, 130, (64,), device="cuda", generator=g, dtype=torch.int32)
    codes = (base[:, None] + d).to(torch.uint8)
    out = torch.zeros(64, 8, 2, device="cuda", dtype=torch.int32)
    _build_fold_helpers()(
        fp4_fold_encode(fp4).data_ptr(),
        codes.data_ptr(),
        base.data_ptr(),
        out.data_ptr(),
    )
    torch.accelerator.synchronize()
    got = out.view(torch.uint8).view(64, 8, 8).view(torch.float8_e4m3fnuz).double()
    nib = torch.stack([fp4 & 0xF, fp4 >> 4], dim=2).view(64, 8).long()
    ref = E2M1.cuda()[nib][:, EVEN_ODD]
    want = ref[:, None, :] * torch.exp2(d.double() - 6)[:, :, None]
    assert torch.equal(got, want)


def _fp4_weights(rows, k, g):
    """Random MXFP4 rows in vLLM's layout: bytes [rows, k / 2] with the low
    nibble the lower K and -0 removed, e8m0 codes [rows, k / 32], and the
    float64 values."""
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    wq = torch.randint(0, 256, (rows, k // 2), **u8)
    fp4_drop_negative_zero_(wq)
    code = torch.randint(112, 128, (rows, k // 32), **u8)
    return wq, code, _fp4_values(wq, code)


def _fp4_values(wq, code):
    """The float64 values of MXFP4 rows (`_fp4_weights`' bytes and codes)."""
    rows, k = wq.shape[0], 2 * wq.shape[1]
    nib = torch.stack([wq & 0xF, wq >> 4], dim=2).view(rows, k).long()
    scale = torch.exp2(code.double() - 127).repeat_interleave(32, 1)
    return E2M1.cuda()[nib] * scale


def _build_ug(s, n_rows, k, slices, fold_experts=0, spread=False):
    """`fold_experts`: the experts of a folded copy (weights942.fold_copy),
    read by gemv_fp4_pair_fast. `spread`: as the spread ug of a step with
    one token tile issues it (the prologue's loads, zero words for the MFMA
    columns no pick reads)."""
    x_row, s_row = G.lds_row(k // 4), G.lds_row(k // 32)
    pairs_cta = WAVES // slices
    # the zero words follow the x rows, in the same array
    ugz_off = s * x_row + 8

    @fx.struct
    class Lds:
        xl: fx.Array[fx.Int32, ugz_off + M.UGZ_WORDS, 16]
        xsl: fx.Array[fx.Int32, s * s_row + 8, 16]

    @fx.union
    class U:
        t: Lds

    name = f"test_ug942_{s}_{n_rows}_{k}_{slices}_{fold_experts}_{int(spread)}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kern(w: Int64, ws: Int64, x8: Int64, x8s: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane, wave = tid % 64, tid // 64
        lds = fx.SharedAllocator().allocate(U).t.peek()
        for src, dst, width, row in (
            (x8, lds.xl.ptr, k // 4, x_row),
            (x8s, lds.xsl.ptr, k // 32, s_row),
        ):
            for i in range_constexpr(-(-s * width // THREADS)):
                u = tid + THREADS * i
                if u < s * width:
                    fx.ptr_store(_ld(src, u), dst + (u // width * row + u % width))
        gpu.barrier()
        p = bid * pairs_cta + wave // slices
        e = p // (n_rows // 32)
        rg0 = 2 * (p % (n_rows // 32))
        ks = wave % slices
        col = fx.min(lane % 16, s - 1)
        rs = SimpleNamespace(ug_k_slices=slices, experts=fold_experts)
        c = {"lane": lane, "rs": rs}
        args = (w, ws, e, n_rows, k, rg0, ks)
        gemv = M.gemv_fp4_pair_fast if fold_experts else M.gemv_fp4_pair_942
        if const_expr(spread):
            # as ug_item_prologue and ug_col_gemv issue it
            c["ugz"] = lds.xl.ptr + ugz_off
            M.ug_zero_b(c)
            pro = M.gemv_942_prologue(c, *args, M.UG_PRO_AHEAD_942)[:3]
            c.update(fold_pro=True, ug_live=lane % 16 < s, ugz_off=ugz_off)
            acc = gemv(c, *args, lds.xl.ptr, lds.xsl.ptr, col, pro)
        else:
            acc = gemv(c, *args, lds.xl.ptr, lds.xsl.ptr, col)
        if lane % 16 < s:
            for t in range_constexpr(2):
                for q in range_constexpr(4):
                    row = (rg0 + t) * 16 + 4 * (lane // 16) + q
                    dst = ((ks * 64 + e) * s + lane % 16) * n_rows + row
                    _st(acc[4 * t + q], out, dst)

    @flyc.jit
    def launch(
        w: Int64,
        ws: Int64,
        x8: Int64,
        x8s: Int64,
        out: Int64,
        grid: fx.Int32,
    ):
        kern(w, ws, x8, x8s, out).launch(grid=(grid,), block=(THREADS,))

    return launch


def test_moe_up_gate_matches_float64():
    """gemv_fp4_pair_942 with FP4 rows in the copy's fp4_tile_major byte
    order, e8m0 codes in codes_tile_rounds order, and activations in LDS as
    FNUZ bytes with each 8-byte chunk in even / odd order."""
    s, experts, n_rows, k, slices = 6, 2, 1152, HIDDEN, 2
    g = torch.Generator(device="cuda").manual_seed(2)
    wq, code, deq = _fp4_weights(experts * n_rows, k, g)
    x = torch.randn(s, k, device="cuda", generator=g) * 2
    x[:, 3] = 300.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=True)
    out = torch.zeros(slices, 64, s, n_rows, device="cuda", dtype=torch.float32)
    grid = experts * (n_rows // 32) // (WAVES // slices)
    _build_ug(s, n_rows, k, slices)(
        fp4_tile_major(wq).data_ptr(),
        codes_tile_rounds(code, M.UG_ROUND_942).data_ptr(),
        x8.data_ptr(),
        xcode.data_ptr(),
        out.data_ptr(),
        grid,
    )
    torch.accelerator.synchronize()
    got = out.sum(0)[:experts]
    ref = torch.einsum("sk,erk->esr", xdeq, deq.view(experts, n_rows, k))
    assert not torch.isnan(got).any()
    assert _rel_err(got, ref) < 1e-5


@pytest.mark.parametrize("s", [1, 6], ids=["one_pick", "six_picks"])
@pytest.mark.parametrize("slices", [2, 4])
def test_moe_up_gate_on_the_folded_copy(s, slices):
    """gemv_fp4_pair_fast on the folded copy of w13 (weights942.fold_copy,
    what the fast build reads at TP8) gives gemv_fp4_pair_942's sums on the
    plain copy of the same weights bit for bit, and they are the float64
    product. Expert 0's codes spread little (the folded path; its all-zero
    blocks carry any code, which the fold replaces), expert 1's too widely
    for the fold (the exact path). This runs on one GPU, so CI covers the
    TP8 width without an 8-GPU node."""
    experts, n_rows, k = 2, 2 * 288, HIDDEN
    g = torch.Generator(device="cuda").manual_seed(5)
    wq, code, _ = _fp4_weights(experts * n_rows, k, g)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    code[:n_rows] = torch.randint(118, 124, (n_rows, k // 32), **u8)
    zero = torch.rand(n_rows, k // 32, device="cuda", generator=g) < 0.1
    wq[:n_rows].view(n_rows, k // 32, 16)[zero] = 0
    code[:n_rows][zero] = 250
    x = torch.randn(s, k, device="cuda", generator=g) * 2
    x[:, 3] = 300.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=True)
    grid = experts * (n_rows // 32) // (WAVES // slices)
    w3, code3 = wq.view(experts, n_rows, k // 2), code.view(experts, n_rows, k // 32)
    plain_copy = (fp4_tile_major(wq), codes_tile_rounds(code, M.UG_ROUND_942))
    fold = fold_copy(w3, code3)
    # (fold experts, spread): the plain copy, the folded one, and at the
    # spread ug's K quarters the folded one as that stage reads it
    builds = [(0, False, plain_copy), (experts, False, fold)]
    if slices == M.UG_QUARTERS:
        builds.append((experts, True, fold))
    outs = []
    for fold_experts, spread, (w, ws) in builds:
        out = torch.zeros(slices, 64, s, n_rows, device="cuda", dtype=torch.float32)
        _build_ug(s, n_rows, k, slices, fold_experts, spread)(
            w.data_ptr(), ws.data_ptr(), x8.data_ptr(), xcode.data_ptr(),
            out.data_ptr(), grid,
        )  # fmt: skip
        torch.accelerator.synchronize()
        outs.append(out[:, :experts])
    plain = outs[0]
    deq = _fp4_values(wq, code).view(experts, n_rows, k)
    ref = torch.einsum("sk,erk->esr", xdeq, deq)
    assert not torch.isnan(plain).any()
    assert _rel_err(plain.sum(0), ref) < 1e-5
    for folded in outs[1:]:
        assert torch.equal(folded, plain)


def test_fast_build_needs_304_cus_and_no_batch_invariance(monkeypatch):
    """A whole layer's K1 and K2 take the fast build (K2 one CTA a CU, on the
    folded copy of w13) only at TP8 on a GPU of 304 compute units, and not
    under VLLM_BATCH_INVARIANT. The FFN launch, TP4 and every other deployment
    keep the 256-CTA kernels and the plain copy: none of their builds selects
    a fast path."""
    from vllm.models.deepseek_v41.amd.mono.common import arch, plan
    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild
    from vllm.models.deepseek_v41.amd.mono.weights942 import folded

    def selected(key):
        return (key.fast, key.tuned_front, key.tuned_seam, key.back_fast)

    fast = current_platform.num_compute_units(0) == plan.FAST_CTAS
    try:
        monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == (plan.FAST_CTAS if fast else plan.BLOCKS)
        assert arch.k2_ctas(4) == plan.BLOCKS
        assert folded(2304 // 8) == fast and not folded(2304 // 4)
        assert selected(MonoBuild(6, 8, 0)) == (fast,) * 4
        for off in (MonoBuild(6, 8, 0, ffn=True), MonoBuild(6, 4, 0)):
            assert off.ctas == plan.BLOCKS and not any(selected(off))
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == plan.BLOCKS
        assert not folded(2304 // 8)
        assert not any(selected(MonoBuild(6, 8, 0)))
        # a gfx942 GPU of another size (the mono layer itself needs 256 CUs)
        monkeypatch.delenv("VLLM_BATCH_INVARIANT")
        monkeypatch.setattr(
            type(current_platform),
            "num_compute_units",
            classmethod(lambda cls, device_id=0: plan.BLOCKS),
        )
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == plan.BLOCKS and not folded(2304 // 8)
        assert not any(selected(MonoBuild(6, 8, 0)))
    finally:
        monkeypatch.undo()
        plan.one_cta_a_cu.cache_clear()


def _build_down(s, experts, inter_real, fast=False):
    """`fast`: the gfx942 fast build's down functions (TP8: the codes as f32
    factors in LDS, the activation scales as f32 in MIDS)."""
    inter = -(-inter_real // 128) * 128
    d = SimpleNamespace(inter_real=inter_real, inter=inter, mid_words=inter // 4)

    @fx.struct
    class Lds:
        fcl: fx.Array[fx.Int32, WAVES * M.down_fc_words(d), 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_down942_{s}_{inter_real}_{int(fast)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(w2: Int64, w2s: Int64, mid: Int64, mids: Int64, out: Int64):
        # FlyDSL keys its compile cache on the source and the scalar closure
        # values. `d` is not a scalar, so `inter_real` is read here as one:
        # otherwise the TP8 build would reuse the TP4 kernel.
        assert d.inter_real == inter_real
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane, wave = tid % 64, tid // 64
        task = bid * WAVES + wave
        e = task // (HIDDEN // 16)
        tt = task % (HIDDEN // 16)
        c = {
            "lane": lane,
            "wave": wave,
            "args": {"w2": w2, "w2_s": w2s},
            "d": d,
            "mid": mid,
            "mids": mids,
            "rs": SimpleNamespace(experts=experts, picks=s),
        }
        kc = d.inter_real // 32
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        if const_expr(fast):
            c["fcl"] = fx.SharedAllocator().allocate(U).t.peek().fcl.ptr
            c.update(M.down_fc_addrs(c))
            wd, sc = M.down_weights_fast(c, e, tt)
            bvs, sxs = M.mid_operands_fast(c, 0, s)
            M.down_fc_store(c, sc[0])
            for b in range_constexpr(kc):
                fv = fx.Vector(
                    fx.ptr_load(
                        c["fc_get"] + 16 * b,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                fcs = [fx.Int32(fv[q]).bitcast(fx.Float32) for q in range(4)]
                sf = sxs[b].bitcast(fx.Float32)
                acc = M.fp4_mfma_fast(acc, wd[b], bvs[b], fcs, sf)
        else:
            wd, sc = M.down_weights_942(c, e, tt)
            bvs, sxs = M.mid_operands_942(c, 0, s)
            for b in range_constexpr(kc):
                codes = [M.code_byte(sc, q * kc + b) for q in range(4)]
                acc = M.fp4_mfma_942(acc, wd[b], bvs[b], codes, sxs[b] - 120)
        if lane % 16 < s:
            for q in range_constexpr(4):
                row = e * HIDDEN + tt * 16 + 4 * (lane // 16) + q
                _st(acc[q], out, (lane % 16) * (experts * HIDDEN) + row)

    @flyc.jit
    def launch(
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
        grid: fx.Int32,
    ):
        kern(w2, w2s, mid, mids, out).launch(grid=(grid,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("tp", [4, 8])
def test_moe_down_matches_float64(tp):
    """down_weights_942, mid_operands_942 and fp4_mfma_942 with w2 in the
    copy's fp4_tile_major byte order, against intermediate rows in the layout
    that ug_mid_store_942 writes. At TP8 a w2 row is 288 wide and ends in one
    K block, which takes the one-dword tail load, and the fast build's
    functions (down_weights_fast, mid_operands_fast, down_fc_store,
    fp4_mfma_fast) give the same sums bit for bit. This runs on one GPU, so
    CI covers the TP8 width without an 8-GPU node."""
    s, experts = 6, 2
    inter_real = 2304 // tp
    inter = -(-inter_real // 128) * 128
    g = torch.Generator(device="cuda").manual_seed(3)
    wq, code, deq = _fp4_weights(experts * HIDDEN, inter_real, g)
    y = torch.randn(s, inter_real, device="cuda", generator=g)
    y[:, 7] = -50.0
    y8, ycode, ydeq = _fnuz_rows(y, q_order=False)
    mid = torch.zeros(s, inter, device="cuda", dtype=torch.uint8)
    mid[:, :inter_real] = y8
    # Within each 128-byte step, the four 8-byte chunks of lane group j are
    # together, and each chunk holds the even K first.
    steps = inter // 128
    mid = mid.view(s, steps, 4, 4, 8)[..., EVEN_ODD].permute(0, 1, 3, 2, 4)
    mid = mid.contiguous().view(s, inter)
    mids = torch.full((s, inter // 32), 127, device="cuda", dtype=torch.int32)
    mids[:, : inter_real // 32] = ycode
    w2 = fp4_tile_major(wq)
    # the fast build's MIDS hold a block's scale as f32, 2^(code - 120)
    scales = torch.exp2(mids.float() - 120).view(torch.int32)
    outs = []
    for fast in (False, True)[: 2 if tp == 8 else 1]:
        out = torch.zeros(s, experts * HIDDEN, device="cuda", dtype=torch.float32)
        _build_down(s, experts, inter_real, fast)(
            w2.data_ptr(),
            code.data_ptr(),
            mid.data_ptr(),
            (scales if fast else mids).data_ptr(),
            out.data_ptr(),
            experts * HIDDEN // 16 // WAVES,
        )
        torch.accelerator.synchronize()
        outs.append(out)
    assert not torch.isnan(outs[0]).any()
    assert _rel_err(outs[0], ydeq @ deq.t()) < 1e-5
    # the fast build's down functions: the same sums bit for bit
    assert all(torch.equal(out, outs[0]) for out in outs)


def _build_contrib(rs):
    picks = rs.picks

    @fx.struct
    class Lds:
        tab: fx.Array[fx.Int32, 2 * picks, 16]
        contrib: fx.Array[fx.Int32, 2 * picks * 8, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_contrib942_{rs.tokens}_{rs.topk}", known_block_size=[THREADS, 1, 1]
    )
    def kern(tab: Int64, v: Int64, out: Int64):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        c = {"contrib": lds.contrib.ptr, "rs": rs}
        for i in range_constexpr(-(-2 * picks // THREADS)):
            u = tid + THREADS * i
            if u < 2 * picks:
                fx.ptr_store(_ld(tab, u), lds.tab.ptr + u)
        gpu.barrier()
        # The words of task 1, so that the task's offset is part of the address.
        for i in range_constexpr(-(-picks * 8 // THREADS)):
            u = tid + THREADS * i
            if u < picks * 8:
                pick, word = u // 8, u % 8
                w = rs.pick_w(lds.tab.ptr, pick)
                a = _ld(v, pick * 16 + 2 * word).bitcast(fx.Float32) * w
                b = _ld(v, pick * 16 + 2 * word + 1).bitcast(fx.Float32) * w
                M.contrib_store_942(c, 1, pick, word, a, b)
        gpu.barrier()
        for i in range_constexpr(-(-picks * 16 // THREADS)):
            u = tid + THREADS * i
            if u < picks * 16:
                _st(M.contrib_load_942(c, 1, u // 16, u % 16), out, u)

    @flyc.jit
    def launch(tab: Int64, v: Int64, out: Int64):
        kern(tab, v, out).launch(grid=(1,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("routing", [(384, 6), (128, 3)], ids=["target", "draft"])
def test_contrib_942_is_bf16_of_product(routing):
    """contrib_store_942 and contrib_load_942 return bf16(v w) for every row of
    every pick of a 42-row step, with w the pick's route weight from the route
    table (RouteShape.pick_w). down_combine rounds this same f32 product on
    gfx950, so the gfx942 combine adds the same values."""
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    experts, topk = routing
    rs = RouteShape(experts, topk, 42, 4)
    g = torch.Generator(device="cuda").manual_seed(4)
    v = torch.randn(rs.picks, 16, device="cuda", generator=g) * 8
    w = torch.rand(rs.tokens, topk, device="cuda", generator=g)
    # A token's route table entries: its topk expert ids, then their weights.
    tab = torch.zeros(rs.tokens, 2, topk, device="cuda", dtype=torch.int32)
    tab[:, 0] = torch.randint(
        0, experts, (rs.tokens, topk), device="cuda", generator=g, dtype=torch.int32
    )
    tab[:, 1] = w.view(torch.int32)
    out = torch.zeros(rs.picks * 16, device="cuda", dtype=torch.float32)
    _build_contrib(rs)(tab.data_ptr(), v.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    ref = (v * w.view(rs.picks, 1)).to(torch.bfloat16).float()
    assert torch.equal(out.view(rs.picks, 16), ref)


def _build_nan_route(rs):
    """stage_route then load_route, then a flat load of each ordered pick.

    The draft's all-NaN scores pick one expert twice. load_route counts picks
    with a token bitmap, so the order table is short and the unread entries stay
    at the sentinel. The flat load of that index is the gather that faults."""
    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Mailbox, Space

    words = rs.tab_words
    tokens, topk = rs.tokens, rs.topk
    n = tokens * topk

    @fx.struct
    class Lds:
        tab: fx.Array[fx.Int32, words, 16]
        red: fx.Array[fx.Float32, 16, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_nan_route_{tokens}_{topk}", known_block_size=[THREADS, 1, 1]
    )
    def kern(logit: Int64, bias: Int64, route: Int64, x: Int64, ids: Int64):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        for i in range_constexpr(-(-words // THREADS)):
            u = tid + THREADS * i
            if u < words:
                fx.ptr_store(fx.Int32(0x7FFFFFFF), lds.tab.ptr + u)
        gpu.barrier()
        mb = Mailbox(fx.Int32(1))
        c = {
            "S": tokens,
            "tid": tid,
            "bid": fx.block_idx.x,
            "lane": tid % 64,
            "wave": tid // 64,
            "rs": rs,
            "red": lds.red.ptr,
            "tab": lds.tab.ptr,
            "args": {"bias": bias},
            "put": mb.put,
            "poll": mb.poll,
            "logit": Addr("logit", Space.SCRATCH, logit),
            "route": Addr("route", Space.SCRATCH, route),
        }
        for t in range_constexpr(tokens):
            M.stage_route(c, t)
        gpu.barrier()
        M.load_route(c, lds.tab.ptr)
        gpu.barrier()
        if tid < n:
            t = tid // topk
            eid = fx.ptr_load(lds.tab.ptr + (t * 2 * topk + tid % topk))
            _st(eid, ids, tid)
            pick = rs.pick_at(lds.tab.ptr, tid)
            at = x + (fx.Int64(pick) // topk) * 4
            ptr = fx.inttoptr(fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4), at)
            # Kept: an unread load is deleted, and so is the fault it raises.
            _st(fx.ptr_load(ptr).bitcast(fx.Int32), ids, n + tid)

    @flyc.jit
    def launch(logit: Int64, bias: Int64, route: Int64, x: Int64, ids: Int64):
        kern(logit, bias, route, x, ids).launch(grid=(1,), block=(THREADS,))

    return launch


def test_nan_draft_route_stays_in_range():
    """10 draft tokens, 128 experts, top-3, every logit NaN.

    This is the gfx942 multi-tile shape from the capture fault. Each token's
    three ids are unique and in range, and the ordered-pick load finishes."""
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    tokens, experts, topk = 10, 128, 3
    rs = RouteShape(experts, topk, tokens, 4)
    parts = M.ROUTER_PARTS
    n_pairs = tokens * experts * parts
    nan_bits = torch.tensor(float("nan")).view(torch.int32)
    logit = torch.empty(n_pairs * 2, device="cuda", dtype=torch.int32)
    logit[0::2] = nan_bits
    logit[1::2] = 1
    route = torch.zeros(
        M.ROUTE_COPIES * tokens * 2 * topk * 2, device="cuda", dtype=torch.int32
    )
    bias = torch.zeros(experts, device="cuda", dtype=torch.float32)
    x = torch.zeros(tokens, device="cuda", dtype=torch.float32)
    ids = torch.full((2 * tokens * topk,), -1, device="cuda", dtype=torch.int32)
    _build_nan_route(rs)(
        logit.data_ptr(),
        bias.data_ptr(),
        route.data_ptr(),
        x.data_ptr(),
        ids.data_ptr(),
    )
    torch.accelerator.synchronize()
    got = ids[: tokens * topk].view(tokens, topk).cpu()
    for row in got.tolist():
        assert all(0 <= e < experts for e in row)
        assert len(set(row)) == topk
