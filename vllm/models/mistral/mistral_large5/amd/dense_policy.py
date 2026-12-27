# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in Nano dense precision maps. Names refer to fused decoder blocks."""

from collections.abc import Iterable
from typing import Any

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
HEAD = "language_model.lm_head"
LAYERS = "language_model.model.layers."
MX8 = "dense_mxfp8"
MX4 = "dense_mxfp4_mixed"
SCREENS = {
    "gdp8": ("gdp",),
    "head8": ("head",),
    "output8": ("output",),
    "latent8": ("latent",),
    "indexer8": ("indexer",),
    "combined8": ("gdp", "head"),
    "gdp4": ("gdp",),
    "dense4": ("dense",),
    "shared4": ("shared",),
    "mixed-v1-mx4": ("gdp", "head", "dense"),
    "combined4": ("gdp", "head", "dense", "shared"),
}


def plan(tier: str, gpu: str, tp: int, screen: str | None = None):
    if tp not in {"gfx1151": (1,), "gfx1201": (2,), "gfx950": (1, 2)}.get(gpu, ()):
        raise ValueError("Unsupported Nano topology")
    if tier not in (MX8, MX4):
        raise ValueError("Unknown Nano precision")
    if screen is not None and (
        screen not in SCREENS or screen.endswith("4") != (tier == MX4)
    ):
        raise ValueError("Screen does not match tier")
    groups = SCREENS[screen or ("mixed-v1-mx4" if tier == MX4 else "combined8")]
    targets = {}
    block = -1
    for symbol in PATTERN:
        block += symbol in "M*"
        root = f"{LAYERS}{block}."
        if symbol == "M":
            if "gdp" in groups:
                targets[root + "self_attn.wqkv_gate"] = "gdp"
            if "output" in groups:
                targets[root + "self_attn.o_proj"] = "output"
        if symbol == "*" and "indexer" in groups:
            targets[root + "self_attn.indexer.wk_weights_proj"] = "indexer"
        if symbol == "E" and "latent" in groups:
            for side in ("up", "down"):
                targets[root + f"mlp.routed_expert_{side}_proj"] = "latent"
        if symbol in "-E":
            group = "dense" if symbol == "-" else "shared"
            if group in groups:
                for leaf in ("w1", "w2"):
                    path = "mlp." if symbol == "-" else "mlp.shared_experts."
                    targets[root + path + leaf] = group
    if "head" in groups:
        targets[HEAD] = "head"
    return {
        name: (
            "mxfp4" if tier == MX4 and group != "head" else "mxfp8",
            "mxfp8" if gpu == "gfx950" and group in ("dense", "shared") else None,
        )
        for name, group in targets.items()
    }


def packed_plan(gpu: str, tp: int, packed_map: str | list[int] | None):
    """Select fused GDP inputs by model layer number, plus the target head."""
    if packed_map is None:
        return plan(MX8, gpu, tp)
    if gpu != "gfx1151":
        raise ValueError("Selective Nano packing requires gfx1151")
    if packed_map == "head8":
        return plan(MX8, gpu, tp, "head8")
    if (
        not isinstance(packed_map, list)
        or not packed_map
        or any(type(i) is not int for i in packed_map)
        or len(set(packed_map)) != len(packed_map)
    ):
        raise ValueError("Expected a nonempty list of unique GDP layer numbers")
    targets = plan(MX8, gpu, tp)
    selected = {f"{LAYERS}{i}.self_attn.wqkv_gate" for i in packed_map}
    if not selected.issubset(targets):
        raise ValueError("Packed map includes a non-GDP layer")
    return {k: v for k, v in targets.items() if k == HEAD or k in selected}


def validate(expected: dict, selected: Iterable[tuple[str, tuple]]) -> None:
    seen = set()
    for name, spec in selected:
        if name in seen or expected.get(name) != spec:
            raise ValueError(f"Duplicate or unexpected Nano target {name}: {spec}")
        seen.add(name)
    if missing := expected.keys() - seen:
        raise ValueError(f"Missing {len(missing)} Nano targets: {sorted(missing)[:3]}")


def source_shapes(targets):
    """Mapped names before TP splitting and GDP fusion."""
    shapes = {}
    for path in targets:
        if path.endswith(".wqkv_gate"):
            prefix = path.removesuffix("wqkv_gate")
            for sub, rows in (
                ("wq", 3072),
                ("wk", 9216),
                ("wv", 4608),
                ("wo_gate", 1536),
            ):
                shapes[prefix + sub + ".weight"] = (rows, 3072)
        elif path == "lm_head":
            shapes["lm_head.weight"] = (262144, 3072)
        elif path.endswith(".o_proj"):
            shapes[path + ".weight"] = (3072, 1536)
        elif path.endswith(".routed_expert_down_proj"):
            shapes[path + ".weight"] = (768, 3072)
        elif path.endswith(".routed_expert_up_proj"):
            shapes[path + ".weight"] = (3072, 768)
        elif path.endswith(".wk_weights_proj"):
            prefix = path.removesuffix("wk_weights_proj")
            shapes[prefix + "wk.weight"] = (128, 3072)
            shapes[prefix + "weights_proj.weight"] = (4, 3072)
        elif path.endswith((".w1", ".w2")):
            n = 4096 if ".shared_experts." in path else 12288
            rows, cols = (n, 3072) if path.endswith(".w1") else (3072, n)
            shapes[path + ".weight"] = (rows, cols)
            shapes[path + ".qscale_weight"] = (rows, cols // 32)
        else:
            raise ValueError(f"Unknown Nano source for {path}")
    return shapes


def audit_pairs(weights: Iterable, targets: set[str]):
    """Check complete source pairs before streaming into the staging loader."""
    pending = source_shapes(targets)
    modules = {n.rpartition(".")[0] for n in pending}
    for name, tensor in weights:
        module, _, key = name.rpartition(".")
        if module in modules and key in ("weight", "qscale_weight", "weight_scale"):
            if name not in pending:
                raise ValueError(f"Duplicate or unexpected source {name}")
            dtype = "torch.float32" if key == "qscale_weight" else "torch.bfloat16"
            if tuple(tensor.shape) != pending.pop(name) or str(tensor.dtype) != dtype:
                raise ValueError(f"Invalid source shape or dtype for {name}")
        yield name, tensor
    if pending:
        raise ValueError(f"Missing checkpoint source: {sorted(pending)[:3]}")


def startup(selected: dict, opts: dict[str, Any], tp, kv, depth, draft) -> str:
    gdp = sum(n.endswith(".wqkv_gate") for n in selected)
    ffn = sum(n.endswith((".mlp.w1", ".mlp.w2")) for n in selected)
    shared = sum(".shared_experts." in n for n in selected)
    shared_fmt = f"{shared} MXFP4" if shared else "native MXFP8"
    head = "MXFP8" if HEAD in selected else "BF16"
    label = "Dense MXFP8" if opts["tier"] == MX8 else "Dense MXFP4 Mixed"
    mode = opts.get("screen", "packed")
    fmt = "MXFP4" if opts["tier"] == MX4 else "MXFP8"
    return (
        f"NemoChonk {label} v1 | lossy, outputs can change | {opts['gpu']} "
        f"| GDP-in={gdp} {fmt} dense={ffn} MXFP4 shared={shared_fmt} "
        f"head={head}/FP32 total={len(selected)} "
        f"| experts=native MXFP4 | backend={mode} TP={tp} KV={kv} "
        f"MTP={depth} draft={draft} | eval=UNQUALIFIED"
    )
