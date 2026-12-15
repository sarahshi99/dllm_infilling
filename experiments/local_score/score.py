"""Candidate-only probabilities. No decoded actions, q or future states as inputs."""
import math

import torch


def distribution_ranked(logits):
    """Same deployed distribution as context_foundation, retaining the existing view."""
    scores = logits.float() / .2
    values, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    cumulative = values.softmax(-1).double().cumsum(-1)
    remove = cumulative > .9
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    remove = torch.zeros_like(remove).scatter(-1, ids, remove)
    scores = scores.masked_fill(remove, -torch.inf)
    return torch.log_softmax(scores, -1), ids


def selected_ids(order, y, m):
    if not 0 <= m < order.numel():
        raise ValueError('invalid competitor count')
    first = order.new_full((1,), y)
    if m == 0:
        return first
    prefix = order[:m]
    shift = (prefix == y).cumsum(0) > 0
    return torch.cat((first, torch.where(shift, order[1:m+1], prefix)))


def project(head, state, ids):
    # The decoder built this mask from chain, position, commit state and memory floor.
    visible = state['history_mask'][0, 0]
    prev = state['position_ids'][0].masked_fill(~visible, -1).argmax()
    u = state['token_ids'][0].gather(0, prev.view(1))
    h = head.embedding(u)[0]
    rows = torch.index_select(head.output.weight, 0, ids)
    return torch.mv(rows, h) * head.output_mask.index_select(0, ids)


def stable_fallback(head, state, order, m):
    """Underflow of FP32 p or R. Leave the entire unselected log-mass untouched."""
    z, y = state['old_logits'][0, 0], state['base_candidate']
    ids = selected_ids(order, y, m)
    logits = z.to(torch.float64, copy=True)
    logits.index_add_(0, ids, project(head, state, ids).double())
    v = float(logits.softmax(0)[y])
    if not math.isfinite(v):
        raise FloatingPointError('invalid local probability')
    return v


def local_score(head, state, order, m, *, fused=False):
    z, y = state['old_logits'][0, 0], state['base_candidate']
    p = z.float().softmax(0)
    if fused:
        from .kernels import fused_terms
        terms = fused_terms(head, state, order, m, p)
    else:
        ids = selected_ids(order, y, m)
        delta = project(head, state, ids)
        mass = p.index_select(0, ids)
        p.index_fill_(0, ids, 0.)
        terms = mass.double().log() + delta.double()
    # Sum the complement instead of subtracting a nearly unit FP32 sum.
    r = p.sum(dtype=torch.float64).view(1)
    logs = torch.cat((terms, r.log()))
    if fused:
        from .kernels import normalize
        v = normalize(logs, m + 1 == z.numel())
    else:
        v = float(logs.softmax(0)[0])
        if not bool(torch.isfinite(terms).all()) or (m+1 < z.numel() and float(r) < 1e-32):
            v = math.nan
    if not math.isfinite(v):
        return stable_fallback(head, state, order, m)
    return v
