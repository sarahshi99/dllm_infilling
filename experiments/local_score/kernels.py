"""One program per selected token. All reductions use the actual, untruncated p."""
import torch
import triton
import triton.language as tl


@triton.jit
def _terms(Z, P, Order, Mask, Tokens, E, W, OutMask, Terms, y,
           K: tl.constexpr, RANK: tl.constexpr, M: tl.constexpr):
    j = tl.program_id(0)
    # Slots increase with position. Only entries exposed by history_mask can win.
    slots = tl.arange(0, 4)
    legal = tl.load(Mask + slots, slots < K, other=0)
    last = tl.max(tl.where(legal, slots, -1), 0)
    u = tl.load(Tokens + last)
    if M == 0:
        v = y
    else:
        # Advance past y exactly when the (j-1)th entry is at or after y.
        i = tl.maximum(j-1, 0)
        t = tl.load(Order + i)
        a = tl.load(Z + t)
        b = tl.load(Z + y)
        shift = (a < b) | ((a == b) & (t >= y))
        v = tl.where(j == 0, y, tl.load(Order + i + shift.to(tl.int32)))
    k = tl.arange(0, RANK)
    h = tl.load(E + u * RANK + k)
    w = tl.load(W + v * RANK + k)
    d = tl.sum(h * w, 0) * tl.load(OutMask + v)
    # Distinct v in each program. P is private to this call, never the logits.
    mass = tl.load(P + v)
    tl.store(Terms + j, tl.log(mass.to(tl.float64)) + d.to(tl.float64))
    tl.store(P + v, 0.)


@triton.jit
def _normalize(Logs, Result, N: tl.constexpr, FULL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    a = tl.load(Logs + i, i < N, other=-float('inf'))
    high = tl.max(a, 0)
    den = tl.sum(tl.exp(a - high), 0)
    bad = tl.max(((i < N-1) & (a == -float('inf'))).to(tl.int32), 0)
    if not FULL:
        bad = bad | (tl.load(Logs + N - 1) < -73.6827229758).to(tl.int32)
    value = tl.exp(tl.load(Logs) - high) / den
    tl.store(Result, tl.where(bad != 0, float('nan'), value))


def fused_terms(head, state, order, m, p):
    terms = p.new_empty(m + 1, dtype=torch.float64)
    mask = state['history_mask']
    _terms[(m+1,)](state['old_logits'], p, order, mask, state['token_ids'],
                   head.embedding.weight, head.output.weight, head.output_mask, terms,
                   state['base_candidate'], mask.numel(), head.output.weight.shape[1], m,
                   num_warps=1)
    return terms


def normalize(logs, full):
    result = logs.new_empty(())
    _normalize[(1,)](logs, result, logs.numel(), full,
                     triton.next_power_of_2(logs.numel()), num_warps=1)
    return float(result)
