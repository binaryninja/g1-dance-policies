"""Antithetic Sep-CMA-ES optimizer for G1-29 Weight-Space Programming.

Adapted from github.com/binaryninja/lagoon-racer-ai with:
  - Antithetic mirrored sampling ([+z, -z])
  - Exact elitism (slot 0 = current mean, slot 1 = all-time elite)
  - Clean serialization / resume state
"""

from __future__ import annotations

import math
from typing import Any

import torch


class SepCMAES:
    """Separable CMA-ES with antithetic sampling & exact elitism for 100-800 dim subspaces."""

    def __init__(
        self,
        dim: int,
        pop_size: int,
        sigma0: float = 0.25,
        device: str | torch.device = "cuda",
        seed: int | None = None,
    ):
        assert pop_size >= 4 and pop_size % 2 == 0, "pop_size must be even and >= 4"
        self.dim = dim
        self.lam = pop_size
        self.mu = max(2, pop_size // 4)
        self.device = torch.device(device)
        self.rng = torch.Generator(device=self.device)
        if seed is not None:
            self.rng.manual_seed(seed)

        w = torch.tensor(
            [math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)],
            dtype=torch.float32,
            device=self.device,
        )
        self.weights = w / w.sum()
        self.mueff = float((self.weights.sum() ** 2 / (self.weights ** 2).sum()).item())

        n = float(dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff),
        )
        scale_diag = min(1.0, (n + 2.0) / 3.0)
        self.c1 = min(0.5, self.c1 * scale_diag)
        self.cmu = min(0.5, self.cmu * scale_diag)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.C_diag = torch.ones(dim, dtype=torch.float32, device=self.device)
        self.ps = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.pc = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.sigma = float(sigma0)
        self.gen = 0

    @torch.no_grad()
    def ask(self, elite: torch.Tensor | None = None, include_zero_gen1: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.lam // 2
        z_half = torch.randn((half, self.dim), device=self.device, generator=self.rng)
        z = torch.cat([z_half, -z_half], dim=0)
        if include_zero_gen1 and self.gen == 0:
            z[0] = 0.0
        elif elite is not None:
            z[0] = 0.0
            d_inv = torch.rsqrt(self.C_diag + 1e-12)
            z[1] = (elite.to(self.device) - self.mean) * d_inv / max(1e-8, self.sigma)
        D_std = torch.sqrt(self.C_diag)
        x = self.mean.unsqueeze(0) + self.sigma * (z * D_std.unsqueeze(0))
        if include_zero_gen1 and self.gen == 0:
            x[0].zero_()
            if elite is not None:
                x[1].copy_(elite.to(self.device))
        return x, z

    @torch.no_grad()
    def tell(self, x: torch.Tensor, z: torch.Tensor, fitness: torch.Tensor) -> dict[str, Any]:
        """Minimize fitness [lam]. Returns summary stats."""
        self.gen += 1
        fit = fitness.to(self.device).float()
        order = torch.argsort(fit, descending=False)
        top = order[: self.mu]

        x_sel = x[top]
        D_std = torch.sqrt(self.C_diag)
        old_mean = self.mean.clone()
        self.mean = (self.weights.unsqueeze(1) * x_sel).sum(dim=0)

        y_w = (self.mean - old_mean) / max(1e-8, self.sigma)
        z_w = y_w / (D_std + 1e-12)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        ps_norm = float(self.ps.norm().item())
        hsig = (
            1.0
            if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN
            else 0.0
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        y_sel = (x_sel - old_mean.unsqueeze(0)) / max(1e-8, self.sigma)
        rank_mu = (self.weights.unsqueeze(1) * (y_sel ** 2)).sum(dim=0)
        self.C_diag = (
            (1.0 - self.c1 - self.cmu) * self.C_diag
            + self.c1 * (self.pc ** 2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C_diag)
            + self.cmu * rank_mu
        )
        self.C_diag = torch.clamp(self.C_diag, 0.02, 25.0)
        self.sigma = float(
            min(1.5, max(0.015, self.sigma * math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0))))
        )

        best_idx = int(order[0].item())
        return {
            "gen": self.gen,
            "best_idx": best_idx,
            "best_fit": float(fit[best_idx].item()),
            "med_fit": float(fit.median().item()),
            "sigma": self.sigma,
        }
