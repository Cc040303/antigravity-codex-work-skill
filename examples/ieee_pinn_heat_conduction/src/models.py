"""Coordinate networks and benchmark definitions."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


ALPHA_X = 1 / (500 * math.pi)**2
ALPHA_Y = 1 / math.pi**2
NOMINAL_A1 = 0.05
NOMINAL_Q = 1.2
ALPHA0 = 0.05
ALPHA2 = 0.015


@dataclass(frozen=True)
class Method:
    embedding: str = "plain"
    hard: bool = False
    causal: bool = False
    rad: bool = False
    adaptive: bool = False
    polish: bool = True
    data_only: bool = False


METHODS = {
    "Vanilla-PINN": Method(),
    "RFF-PINN": Method(embedding="rff"),
    "Causal-PINN": Method(causal=True),
    "SA-PINN": Method(adaptive=True),
    "FMC-PINN": Method("amf", hard=True, causal=True, rad=True),
    "w/o AMF": Method(hard=True, causal=True, rad=True),
    "w/o Hard-BC/IC": Method("amf", causal=True, rad=True),
    "w/o Causal-RAD": Method("amf", hard=True),
    "w/o L-BFGS": Method("amf", hard=True, causal=True, rad=True, polish=False),
    "Data-MLP": Method(data_only=True),
    "FMC-PINN-Inv": Method("amf", hard=True, causal=True, rad=True),
    "Vanilla-PINN-Inv": Method(),
}


def initial(x, benchmark):
    x_frequency, amplitude = (20, 1.0) if benchmark == "A" else (1, 0.2)
    return amplitude * torch.sin(x_frequency * math.pi * x[:, :1]) * torch.sin(math.pi * x[:, 1:2])


def diffusivity(x, alpha0, alpha1):
    a, b = x[:, :1], x[:, 1:2]
    gaussian = torch.exp(-((a - 0.35).square() + (b - 0.65).square()) / (2 * 0.16**2))
    return alpha0 + alpha1 * gaussian + ALPHA2 * torch.sin(math.pi * a) * torch.sin(math.pi * b)


def source(x, strength):
    a, b, t = x[:, :1], x[:, 1:2], x[:, 2:3]
    return strength * torch.exp(-30 * ((a - 0.5).square() + (b - 0.5).square())) * (
        1 - 0.3 * torch.cos(2 * math.pi * t)
    )


def mlp(inputs, width, depth):
    layers = []
    for i in range(depth):
        layer = nn.Linear(inputs if i == 0 else width, width)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
    final = nn.Linear(width, 1)
    nn.init.xavier_uniform_(final.weight, gain=0.2)
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


class Temperature(nn.Module):
    def __init__(self, benchmark, parametric, method, width=152):
        super().__init__()
        self.benchmark = benchmark
        self.method = method
        self.horizon = 5.0 if benchmark == "A" else 1.0
        self.parametric = parametric
        inputs = 5 if parametric else 3
        if method.embedding == "rff":
            # One isotropic Gaussian band on unit-cube coordinates.
            self.register_buffer("projections", torch.randn(3, 8) * (2 * math.pi))
            inputs += 16
        elif method.embedding == "amf":
            bands = ([1, 5, 10, 20], [1, 2, 3, 4]) if benchmark == "A" else (
                [1, 2, 3, 4], [1, 2, 3, 4]
            )
            self.register_buffer("bands", torch.tensor(bands, dtype=torch.float32) * math.pi)
            inputs += 16
        self.network = mlp(inputs, width, 4)

    def forward(self, x):
        unit = torch.cat((x[:, :2], x[:, 2:3] / self.horizon), dim=1)
        pieces = [unit * 2 - 1]
        if self.parametric:
            alpha1 = (x[:, 3:4] - 0.05) / 0.03
            strength = (x[:, 4:5] - 1.2) / 0.4
            pieces.extend((alpha1, strength))
        if self.method.embedding == "rff":
            phase = unit @ self.projections
            pieces.extend((phase.sin(), phase.cos()))
        elif self.method.embedding == "amf":
            phase = (x[:, :2, None] * self.bands).flatten(1)
            pieces.extend((phase.sin(), phase.cos()))
        correction = self.network(torch.cat(pieces, dim=1))
        if self.method.hard:
            a, b, t = x[:, :1], x[:, 1:2], x[:, 2:3]
            # Fixed lifting rates leave the temperature evolution to the network
            # and are independent of the unknown coefficients in inversion.
            rate = 0.5 if self.benchmark == "A" else 0.8
            lifting = initial(x, self.benchmark) * torch.exp(-rate * t)
            distance = 16 * a * (1 - a) * b * (1 - b)
            correction = lifting + distance * (-torch.expm1(-2 * t)) * correction
        return correction


class FieldDiffusivity(nn.Module):
    minimum = 0.005

    def __init__(self):
        super().__init__()
        self.network = mlp(2, 32, 3)
        with torch.no_grad():
            self.network[-1].weight.mul_(0.25)
            self.network[-1].bias.fill_(math.log(math.expm1(0.07 - self.minimum)))

    def forward(self, x):
        return self.minimum + F.softplus(self.network(2 * x[:, :2] - 1))


class ScalarDiffusivity(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.log(torch.expm1(torch.tensor([0.07, 0.03]) / 0.05)))

    def coefficients(self):
        return 0.05 * F.softplus(self.raw)

    def forward(self, x):
        alpha0, alpha1 = self.coefficients()
        return diffusivity(x, alpha0, alpha1)
