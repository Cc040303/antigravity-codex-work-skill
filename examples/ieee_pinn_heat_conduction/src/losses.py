"""Strong-form PDE residual and weighting in physical coordinates."""

import torch

from models import ALPHA0, ALPHA_X, ALPHA_Y, NOMINAL_A1, NOMINAL_Q, diffusivity, source


def derivative(y, x, graph=True):
    return torch.autograd.grad(y.sum(), x, create_graph=graph, retain_graph=True)[0]


def residual(model, points, alpha_model=None, training=True):
    x = points.detach().requires_grad_(True)
    first = derivative(model(x), x)
    uxx = derivative(first[:, :1], x, training)[:, :1]
    uyy = derivative(first[:, 1:2], x, training)[:, 1:2]
    ut = first[:, 2:3]
    if model.benchmark == "A":
        return ut - ALPHA_X * uxx - ALPHA_Y * uyy, None
    a1 = x[:, 3:4] if model.parametric else NOMINAL_A1
    strength = x[:, 4:5] if model.parametric else NOMINAL_Q
    alpha = diffusivity(x, ALPHA0, a1) if alpha_model is None else alpha_model(x)
    alpha_xy = derivative(alpha, x, training)[:, :2]
    div = alpha * (uxx + uyy) + (alpha_xy * first[:, :2]).sum(dim=1, keepdim=True)
    return ut - div - source(x, strength), alpha_xy


def causal_weights(errors, slices=4, epsilon=1.0):
    means = errors.detach().reshape(slices, -1).mean(dim=1)
    previous = torch.cat((means.new_zeros(1), means[:-1].cumsum(dim=0)))
    return torch.exp(-epsilon * previous).repeat_interleave(errors.numel() // slices)


def error_metrics(pred, tru):
    reference = tru.ravel().astype("float64")
    delta = pred.ravel().astype("float64") - reference
    return {
        "u_rel_l2": float((delta @ delta / (reference @ reference)) ** 0.5),
        "u_mae": float(abs(delta).mean()),
        "u_linf": float(abs(delta).max()),
    }
