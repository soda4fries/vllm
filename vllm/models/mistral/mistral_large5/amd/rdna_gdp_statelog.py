# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative GDP windows that write one state and a log on gfx1151.

`rdna_decode._gdp_step` stores a 768 KiB state for every row it verifies. The first
row of a window is always accepted, so here slot 0 takes the state after that row and
slot 1 takes the updates of the later rows, 54 KiB each. The next window replays the
accepted ones, with the multiply-adds of the forward pass, before its own rows.

Slot 1 holds two logs, because all value tiles of a head read the same keys and a
window must not write the log it replays. A slot is [H, 16, 512] in tiles of four value
rows, and a tile of the log slot holds, for R = LOG_ROWS,
    value deltas [2, R, 3, 4] | decay [2, R] | from 128: up to three keys [128]
Key j of row r in log l is vector (l * R + r) * 3 + j, dealt round-robin to the tiles.
Tiles write nothing outside their own part of a slot, so one that has yet to read its
state from slot 1 (see mode 0) cannot find it overwritten.

`mode` [blocks, H * 16], indexed by slot 0, says how a request's slots are to be read:
0 if every slot holds the state after its row, else which log (1 or 2) follows slot 0.
Every tile owns an entry. After a prefill one token is accepted and nothing is
replayed, whatever the entry says.

The last row of a window may be a runner-up draft (see runner_up), so the accepted rows
need not be the first ones. The bits of `mode` above the log list them: two bits per
place i, the log row to replay there XOR i. All zero is every row in order.
"""

import torch

from vllm.triton_utils import tl, triton

MAX_LOG_ROWS = 4  # 2 * R * 13 values below 128, 6 * R keys in 3 * 16 places


@triton.jit
def _commit(
    State,
    Mode,
    Slots,
    Starts,
    Accepted,
    stride_state,
    stride_slot,
    stride_step,
    H: tl.constexpr,
    LOG_ROWS: tl.constexpr,
):
    """Replay a request's accepted rows on slot 0, one tile of four value rows."""
    seq = tl.program_id(1)
    h = tl.program_id(0) // 16
    tile = tl.program_id(0) % 16
    slots = Slots + seq * stride_slot
    slot0 = tl.load(slots).to(tl.int64)
    if slot0 <= 0 or tl.load(Starts + seq + 1) == tl.load(Starts + seq):
        return
    accepted = tl.load(Accepted + seq) - 1
    mode_ptr = Mode + (slot0 * H + h) * 16 + tile
    mode = tl.load(mode_ptr)
    slot = tl.where(mode == 0, tl.load(slots + accepted * stride_step), slot0)
    d = tl.arange(0, 128)
    v = tl.arange(0, 4)
    ptr = State + (h * 64 + tile * 4 + v[:, None]) * 128 + d[None, :]
    state = tl.load(ptr + slot.to(tl.int64) * stride_state)
    log = State + tl.load(slots + stride_step).to(tl.int64) * stride_state + h * 8192
    for row in range(tl.where(mode == 0, 0, accepted)):
        entry = ((mode & 3) - 1) * LOG_ROWS + (((mode >> (2 + 2 * row)) & 3) ^ row)
        state *= tl.load(log + tile * 512 + LOG_ROWS * 24 + entry)
        for j in tl.static_range(3):
            vector = entry * 3 + j
            key = tl.load(log + vector % 16 * 512 + 128 + vector // 16 * 128 + d)
            delta = tl.load(log + tile * 512 + entry * 12 + j * 4 + v)
            state = tl.math.fma(
                tl.broadcast_to(delta[:, None], (4, 128)),
                tl.broadcast_to(key[None, :], (4, 128)),
                state,
            )
    tl.store(ptr + slot0 * stride_state, state)
    tl.store(mode_ptr, 0)


def new_mode(state: torch.Tensor, slots: int) -> torch.Tensor:
    """The mode table of a state pool with `slots` slots per request."""
    mode = state.new_zeros((state.shape[0], state.shape[1] * 16), dtype=torch.int32)
    # Compile `commit` now, on the null slot. A request may need it first.
    null = mode.new_zeros((1, slots))
    commit(state, mode, null, null[0, :2], null[0, :1])
    return mode


def commit(state, mode, slots, starts, accepted) -> torch.Tensor:
    """Leave each request's accepted state in slot 0 for kernels that read whole
    states. Returns the accepted counts that select it."""
    heads = state.shape[1]
    _commit[(heads * 16, slots.size(0))](
        state,
        mode,
        slots,
        starts,
        accepted,
        state.stride(0),
        slots.stride(0),
        slots.stride(1),
        heads,
        slots.size(1) - 1,
        num_warps=1,
    )
    return torch.ones_like(accepted)
