"""Zero-dependency pure-NumPy G1WSPSubspace forward pass & Sep-CMA-ES optimizer.

Shared cleanly by Track 1, Track 2B, Track 3, and Track 4 exact-1 kHz CPU evaluators
(works in .venv without torch or flip-specific imports).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


class NumpyWSPActor:
    """Bit-exact float32 NumPy instantiation of G1WSPSubspace for a single vector u [D]."""

    def __init__(self, spec: dict[str, np.ndarray], u: np.ndarray):
        th = (spec["theta0"] + u.astype(np.float32) * spec["scales"]).astype(np.float32)
        self.obs_mean = spec["obs_mean"][0]
        self.inv_std = 1.0 / (spec["obs_std"][0] + float(spec["eps"]))

        r0, r2, r4 = spec["r0"], spec["r2"], spec["r4"]
        W0 = spec["W0_base"].copy()
        b0 = spec["b0_base"].copy()
        W2 = spec["W2_base"].copy()
        b2 = spec["b2_base"].copy()
        W4 = spec["W4_base"].copy()
        b4 = spec["b4_base"].copy()
        W6 = spec["W6_base"].copy()
        b6 = spec["b6_base"].copy()

        if len(r0) > 0:
            w0_w = spec["w0_fixed"].copy()
            b0_w = spec["b0_fixed"].copy()
            if len(spec["l0_rows"]) > 0:
                w0_w[spec["l0_rows"], spec["l0_cols"]] = th[spec["l0_u_idx"]]
            s0, s1 = spec["l0_b_slice"]
            if s0 >= 0:
                b0_w = th[s0:s1]
            W0[r0] = w0_w
            b0[r0] = b0_w

            w2_w = spec["w2_fixed"].copy()
            b2_w = spec["b2_fixed"].copy()
            if len(spec["l2_rr"]) > 0:
                a0, a1 = spec["l2_sl"]
                w2_w[spec["l2_rr"], spec["l2_cc"]] = th[a0:a1]
            s0, s1 = spec["l2_b_slice"]
            if s0 >= 0:
                b2_w = th[s0:s1]
            W2[np.ix_(r2, r0)] = w2_w
            b2[r2] = b2_w

            w4_w = spec["w4_fixed"].copy()
            b4_w = spec["b4_fixed"].copy()
            if len(spec["l4_rr"]) > 0:
                a0, a1 = spec["l4_sl"]
                w4_w[spec["l4_rr"], spec["l4_cc"]] = th[a0:a1]
            s0, s1 = spec["l4_b_slice"]
            if s0 >= 0:
                b4_w = th[s0:s1]
            W4[np.ix_(r4, r2)] = w4_w
            b4[r4] = b4_w

        C_mat = spec["C_mat"]
        n_ch = C_mat.shape[1]

        s0, s1 = spec["w6_wsp_slice"]
        if s0 >= 0:
            w_ch = th[s0:s1].reshape(n_ch, len(r4))
            W6[:, r4] = C_mat @ w_ch

        s0, s1 = spec["w6_ex_slice"]
        if s0 >= 0:
            top_k = len(spec["top_h4_idx"])
            d_ch = th[s0:s1].reshape(n_ch, top_k)
            W6[:, spec["top_h4_idx"]] += C_mat @ d_ch

        s0, s1 = spec["b6_slice"]
        if s0 >= 0:
            b6 += C_mat @ th[s0:s1]

        self.W0T, self.b0 = W0.T.copy(), b0
        self.W2T, self.b2 = W2.T.copy(), b2
        self.W4T, self.b4 = W4.T.copy(), b4
        self.W6T, self.b6 = W6.T.copy(), b6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xn = (x - self.obs_mean) * self.inv_std
        h0 = _elu(xn @ self.W0T + self.b0)
        h2 = _elu(h0 @ self.W2T + self.b2)
        h4 = _elu(h2 @ self.W4T + self.b4)
        return h4 @ self.W6T + self.b6


class NumpySepCMAES:
    """Exact pure-NumPy Sep-CMA-ES with antithetic sampling & exact elitism."""

    def __init__(self, dim: int, pop_size: int, sigma0: float = 0.25, seed: int = 42):
        assert pop_size >= 4 and pop_size % 2 == 0
        self.dim = dim
        self.lam = pop_size
        self.mu = max(2, pop_size // 4)
        self.rng = np.random.default_rng(seed)

        w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = w / w.sum()
        self.mueff = float((self.weights.sum() ** 2) / (self.weights ** 2).sum())

        n = float(dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff))
        scale_diag = min(1.0, (n + 2.0) / 3.0)
        self.c1 = min(0.5, self.c1 * scale_diag)
        self.cmu = min(0.5, self.cmu * scale_diag)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = np.zeros(dim, dtype=np.float64)
        self.C_diag = np.ones(dim, dtype=np.float64)
        self.ps = np.zeros(dim, dtype=np.float64)
        self.pc = np.zeros(dim, dtype=np.float64)
        self.sigma = float(sigma0)
        self.gen = 0

    def ask(self, elite: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        half = self.lam // 2
        z_half = self.rng.standard_normal((half, self.dim))
        z = np.vstack([z_half, -z_half])
        if self.gen == 0:
            z[0] = 0.0
        elif elite is not None:
            z[0] = 0.0
            z[1] = (elite - self.mean) / (np.sqrt(self.C_diag + 1e-12) * max(1e-8, self.sigma))
        D_std = np.sqrt(self.C_diag)
        x = self.mean[None, :] + self.sigma * (z * D_std[None, :])
        if self.gen == 0:
            x[0] = self.mean.copy()
        return x.astype(np.float32), z

    def tell(self, x: np.ndarray, z: np.ndarray, fitness: np.ndarray) -> dict[str, Any]:
        self.gen += 1
        order = np.argsort(fitness)
        top = order[: self.mu]
        x_sel = x[top].astype(np.float64)
        D_std = np.sqrt(self.C_diag)
        old_mean = self.mean.copy()
        self.mean = (self.weights[:, None] * x_sel).sum(axis=0)

        y_w = (self.mean - old_mean) / max(1e-8, self.sigma)
        z_w = y_w / (D_std + 1e-12)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        y_sel = (x_sel - old_mean[None, :]) / max(1e-8, self.sigma)
        rank_mu = (self.weights[:, None] * (y_sel ** 2)).sum(axis=0)
        self.C_diag = (
            (1.0 - self.c1 - self.cmu) * self.C_diag
            + self.c1 * (self.pc ** 2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C_diag)
            + self.cmu * rank_mu
        )
        self.C_diag = np.clip(self.C_diag, 0.02, 25.0)
        self.sigma = float(min(1.5, max(0.015, self.sigma * math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0)))))
        best_idx = int(order[0])
        return {"gen": self.gen, "best_idx": best_idx, "best_fit": float(fitness[best_idx]), "med_fit": float(np.median(fitness)), "sigma": self.sigma}
