# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 MXFP8 tiles keep the waits that neither the hardware nor LLVM adds.

The DMA into LDS counts on vmcnt and ds_read on lgkmcnt. LLVM does not order a
refill after the reads of the slot, so the kernels must. LLVM pads the reads of an
MFMA result, but not those in inline assembly, so the kernels must not have any.
This compiles for gfx950 on the CPU and needs no GPU.
"""

import inspect

import pytest
import regex as re

flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")
pytest.importorskip("aiter")

from vllm.models.mistral.mistral_large5.amd import (  # noqa: E402
    gfx950_attn_region_fly as region,
)
from vllm.models.mistral.mistral_large5.amd import (  # noqa: E402
    gfx950_mx8_up_fly as up,
)

SLOT = 2048  # bytes of one K step: 16 rows x 128
# CDNA4 ISA, table 38: from an 8-pass MFMA to a VALU or memory use of its result.
MFMA = "v_mfma_scale_f32_16x16x128_f8f6f4"
MFMA_WAIT = 12


def _unordered_refills(isa: str) -> list[str]:
    """DMAs into a ring slot whose ds_reads may still be in flight."""
    m0, reads, bad = 0, set(), []
    for line in isa.splitlines():
        op, _, args = line.split(";")[0].strip().partition(" ")
        offset = re.search(r"offset:(\d+)", args)
        at = int(offset[1]) if offset else 0
        if op.startswith("s_mov") and args.startswith("m0,"):
            m0 = int(args.split(",")[1], 0)
        elif op.startswith("ds_read"):
            reads.add(at // SLOT)
        elif op == "s_waitcnt" and "lgkmcnt(0)" in args:
            reads.clear()
        elif op.startswith("global_load_lds") and (m0 + at) // SLOT in reads:
            bad.append(line.strip())
    return bad


def _regs(operands: str) -> set[int]:
    spans = re.findall(r"\bv(?:(\d+)|\[(\d+):(\d+)\])", operands)
    return {r for n, lo, hi in spans for r in range(int(n or lo), int(n or hi) + 1)}


def _early_mfma_uses(isa: str) -> list[str]:
    """Uses of an MFMA result that come too early or that LLVM cannot see."""
    clock, inline, ready, bad = 0, False, {}, []
    for line in isa.splitlines():
        if "#ASM" in line:
            inline = "#ASMSTART" in line
        op, _, args = line.split(";")[0].strip().partition(" ")
        if not re.match(r"(v|s|ds|global)_", op):
            continue
        clock += int(args) + 1 if op == "s_nop" else 1
        dst, _, src = ("", "", args) if "store" in op else args.partition(", ")
        if op.startswith("v_mfma"):
            assert op.startswith(MFMA)
            ready |= dict.fromkeys(_regs(dst), clock + MFMA_WAIT)
        elif not op.startswith("s_"):
            early = any(clock <= ready.get(r, 0) for r in _regs(args))
            if early or inline and _regs(src) & ready.keys():
                bad.append(f"{op} {args}")
            ready = {r: at for r, at in ready.items() if r not in _regs(dst)}
        elif op in ("s_branch", "s_endpgm"):  # the next line is another path
            ready = {}
    return bad


def _compile(launch, module, monkeypatch, tmp_path) -> tuple[str, list]:
    """The gfx950 assembly, and the ring's operations in program order."""
    events = []

    def record(owner, name):
        op = getattr(owner, name)

        def call(*args, **kwargs):
            events.append((name, kwargs))
            return op(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    record(module, "_load8")
    for name in ("global_load_async_lds", "wait_asyncmark", "s_waitcnt"):
        record(fx.rocdl, name)
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    zero = {fx.Float32: fx.Float32(0.0), fx.Int32: fx.Int32(32)}
    zero[fx.Stream] = fx.Stream(None)
    types = [p.annotation for p in inspect.signature(launch.func).parameters.values()]
    args = [zero.get(t, fx.Int64(0)) for t in types]
    flyc.compile(launch, *args, compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    return path.read_text(), events


def _check(isa: str, events: list) -> None:
    drains = [i for i, (name, _) in enumerate(events) if name == "wait_asyncmark"]
    assert len(drains) == region.STEPS
    for i in drains:
        read, wait = events[i + 1 : i + 3]
        assert read[0] == "_load8"
        assert wait == ("s_waitcnt", {"lgkmcnt": 0})
    assert isa.count("global_load_lds_dwordx4") == 2 * region.STEPS
    assert not _unordered_refills(isa)
    assert MFMA in isa and not _early_mfma_uses(isa)


# TP1 projects to 4,608 columns with an FP8 cache and TP2 to 2,560 with BF16.
@pytest.mark.parametrize(
    "rows,width,fp8",
    [(n, 4608, True) for n in (1, 4, 8, 32)] + [(n, 2560, False) for n in (1, 4, 8)],
)
def test_attention_ring(rows, width, fp8, monkeypatch, tmp_path):
    store = region._build_store.__wrapped__(rows, width, 64, 64, fp8)
    project = region._build_project.__wrapped__(rows, width, True)
    for name, launch in (("store", store), ("project", project)):
        with monkeypatch.context() as patch:
            _check(*_compile(launch, region, patch, tmp_path / name))


def test_mx8_up_ring(monkeypatch, tmp_path):
    isa, events = _compile(up.build.__wrapped__(), up, monkeypatch, tmp_path)
    _check(isa, events)


def test_unordered_refills_flags_the_old_store_kernel():
    """The sequence rocJITsu reported in ml5_attn_store at 4 rows."""
    old = """
        s_movk_i32 m0, 0x2800
        ds_read_b128 v[84:87], v0 offset:10240
        ds_read_b128 v[88:91], v12 offset:10240
        global_load_lds_dwordx4 v[2:3], off
        s_waitcnt lgkmcnt(0)
    """
    assert _unordered_refills(old) == ["global_load_lds_dwordx4 v[2:3], off"]
    head, wait = old.rsplit("global_load", 1)[0], "s_waitcnt lgkmcnt(0)\n"
    assert not _unordered_refills(head + wait + "global_load_lds_dwordx4 v[2:3], off")


def test_early_mfma_uses_flags_inline_assembly():
    """The end of the query projection in ml5_attn_store at 1 row."""
    pack = "v_cvt_pk_bf16_f32 v0, v0, v1"
    isa = f"{MFMA} v[0:3], v[82:89], v[12:19], v[4:7], v1, v0\ns_nop {{}}\n"
    assert _early_mfma_uses(isa.format(10) + pack) == [pack]
    assert not _early_mfma_uses(isa.format(11) + pack)
    inline = f";;#ASMSTART\n{pack}\n;;#ASMEND"
    assert _early_mfma_uses(isa.format(11) + inline) == [pack]
