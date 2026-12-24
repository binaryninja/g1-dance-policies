"""G1WSPSubspace: Surgical 3-layer Weight-Space Programming subspace for Unitree G1-29 rsl_rl actors.

Supports:
  - Arbitrary 3-hidden-layer MLP widths (512-256-128-29 and 1024-512-256-29)
  - Isolated ridge-folded hidden registers (R0, R2, R4) with strict zero-cross-talk guarantee
  - Sparse semantic input masks per reclaimed mlp.0 neuron + compiled ELU priors
  - Zero-perturbation warm-start: u = 0 reproduces the folded baseline BIT-EXACTLY
  - Action-group & L/R-symmetric readout factoring (keeps D in 200-600 = <0.2% of actor params)
  - Fast GPU batched torch.bmm evaluation [P, K, D_in] -> [P, K, 29]
  - Bit-exact materialization back into standard rsl_rl actor_state_dict (<1e-5 parity)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from common import G1Actor, JOINT_GROUPS, LR_PAIRS


@dataclass
class CircuitSpec:
    """Sparse input masks and optional prior initializations for reclaimed registers."""

    # Per-reclaimed-mlp.0 neuron list of input column indices
    l0_inputs: list[list[int]]
    # Optional prior weights/biases for reclaimed mlp.0 [R0, D_in], [R0]
    w0_prior: torch.Tensor | None = None
    b0_prior: torch.Tensor | None = None
    # Optional prior weights/biases for reclaimed mlp.2 [R2, R0], [R2]
    w2_prior: torch.Tensor | None = None
    b2_prior: torch.Tensor | None = None
    # Optional prior weights/biases for reclaimed mlp.4 [R4, R2], [R4]
    w4_prior: torch.Tensor | None = None
    b4_prior: torch.Tensor | None = None
    # Which layers of the reclaimed register stack are trainable in u
    train_l0: bool = True
    train_l2: bool = True
    train_l4: bool = True
    # Optional low-rank or sparse connectivity for w2/w4 (default dense inside tiny R0->R2->R4)
    w2_mask: torch.Tensor | None = None  # [R2, R0] bool
    w4_mask: torch.Tensor | None = None  # [R4, R2] bool


@dataclass
class ReadoutSpec:
    """Specifies which readout (mlp.6) weights & biases are included in the surgical subspace."""

    # Target action joint indices (0..28) that receive updates from reclaimed R4 and/or top-K existing neurons
    action_joints: list[int] = field(default_factory=lambda: list(range(29)))
    # If True, tie L/R mirror joint pairs with exact URDF mirror signs (cuts head dim nearly in half!)
    symmetric_lr: bool = False
    # Number of top active existing mlp.4 neurons whose readout weights into action_joints are tunable
    top_existing_k: int = 32
    # Whether to also tune readout biases for action_joints
    tune_bias: bool = True
    # Whether reclaimed R4 neurons read out into action_joints
    use_wsp_registers: bool = True
    # Explicit per-group parameter scales
    scale_l0: float = 0.30
    scale_l2: float = 0.25
    scale_l4: float = 0.20
    scale_wsp_head: float = 0.12
    scale_existing_head: float = 0.025
    scale_bias: float = 0.06


def _build_action_basis(action_joints: list[int], symmetric_lr: bool) -> list[list[tuple[int, float]]]:
    """Return a list of basis channels, each a list of (joint_idx, sign) pairs.

    If symmetric_lr=False, each joint j is its own channel [(j, +1.0)].
    If symmetric_lr=True, any (L, R, sgn) pair where both L and R are in action_joints becomes
    a single tied channel [(L, +1.0), (R, sgn)], and unpaired joints (e.g. waist_pitch=14) stay solo.
    """
    jset = set(action_joints)
    channels: list[list[tuple[int, float]]] = []
    used: set[int] = set()
    if symmetric_lr:
        for l_i, r_i, sgn in LR_PAIRS:
            if l_i in jset and r_i in jset:
                channels.append([(l_i, 1.0), (r_i, sgn)])
                used.add(l_i)
                used.add(r_i)
    for j in sorted(action_joints):
        if j not in used:
            channels.append([(j, 1.0)])
            used.add(j)
    return channels


class G1WSPSubspace:
    """Maps flat unit-scaled vectors u [P, D] to batched 3-hidden-layer G1Actor forward passes."""

    def __init__(
        self,
        folded_actor: G1Actor,
        reclaimed: dict[str, list[int]],
        circuit: CircuitSpec | None,
        readout: ReadoutSpec,
        obs_sample: torch.Tensor | None = None,
        device: str | torch.device = "cuda",
    ):
        self.device = torch.device(device)
        self.base = copy.deepcopy(folded_actor).to(self.device).eval()
        self.obs_dim = self.base.obs_dim
        self.act_dim = self.base.act_dim
        lin = self.base.linear_indices
        assert len(lin) == 4, f"Expected 3 hidden layers + readout (4 linears), got {lin}"
        self.lin = lin

        self.r0 = list(reclaimed.get(f"mlp.{lin[0]}", []))
        self.r2 = list(reclaimed.get(f"mlp.{lin[1]}", []))
        self.r4 = list(reclaimed.get(f"mlp.{lin[2]}", []))
        self.R0, self.R2, self.R4 = len(self.r0), len(self.r2), len(self.r4)
        self.has_registers = (self.R0 > 0 and self.R2 > 0 and self.R4 > 0 and readout.use_wsp_registers and circuit is not None)

        self.r0_t = torch.tensor(self.r0, dtype=torch.long, device=self.device)
        self.r2_t = torch.tensor(self.r2, dtype=torch.long, device=self.device)
        self.r4_t = torch.tensor(self.r4, dtype=torch.long, device=self.device)

        # Frozen base matrices (enforce strict zero decoupling of reclaimed registers!)
        self.W0_base = self.base.linear(lin[0]).weight.detach().clone()
        self.b0_base = self.base.linear(lin[0]).bias.detach().clone()
        self.W2_base = self.base.linear(lin[1]).weight.detach().clone()
        self.b2_base = self.base.linear(lin[1]).bias.detach().clone()
        self.W4_base = self.base.linear(lin[2]).weight.detach().clone()
        self.b4_base = self.base.linear(lin[2]).bias.detach().clone()
        self.W6_base = self.base.linear(lin[3]).weight.detach().clone()
        self.b6_base = self.base.linear(lin[3]).bias.detach().clone()

        if self.has_registers:
            self.W0_base[self.r0_t, :] = 0.0
            self.b0_base[self.r0_t] = 0.0
            self.W2_base[self.r2_t, :] = 0.0
            self.W2_base[:, self.r0_t] = 0.0
            self.b2_base[self.r2_t] = 0.0
            self.W4_base[self.r4_t, :] = 0.0
            self.W4_base[:, self.r2_t] = 0.0
            self.b4_base[self.r4_t] = 0.0
            self.W6_base[:, self.r4_t] = 0.0

        self.channels = _build_action_basis(readout.action_joints, readout.symmetric_lr)
        self.n_channels = len(self.channels)

        # Select top-K active existing mlp.4 neurons for the chosen action_joints
        H4 = self.W6_base.shape[1]
        r4_set = set(self.r4) if self.has_registers else set()
        rem4 = [i for i in range(H4) if i not in r4_set]
        rem4_t = torch.tensor(rem4, dtype=torch.long, device=self.device)
        j_t = torch.tensor(readout.action_joints, dtype=torch.long, device=self.device)
        if obs_sample is not None:
            with torch.no_grad():
                _, _, hs = self.base.forward_with_internals(obs_sample.to(self.device).float())
                h4_std = hs[-1].std(dim=0)
            imp4 = self.W6_base[j_t][:, rem4_t].abs().sum(dim=0) * h4_std[rem4_t]
        else:
            imp4 = self.W6_base[j_t][:, rem4_t].abs().sum(dim=0)

        k_eff = min(readout.top_existing_k, len(rem4))
        self.top_h4_idx = rem4_t[torch.argsort(imp4, descending=True)[:k_eff]] if k_eff > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        self.top_k = k_eff

        # Pack parameter layout (theta0, scales)
        init_vals: list[float] = []
        scales: list[float] = []
        offset = 0

        self.l0_slices: list[tuple[int, torch.Tensor, int, int]] = []
        self.l0_b_slice: tuple[int, int] | None = None
        self.l2_w_idx: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
        self.l2_b_slice: tuple[int, int] | None = None
        self.l4_w_idx: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
        self.l4_b_slice: tuple[int, int] | None = None
        self.w6_wsp_slice: tuple[int, int] | None = None
        self.w6_ex_slice: tuple[int, int] | None = None
        self.b6_slice: tuple[int, int] | None = None

        # Fixed priors (used even when a layer is frozen!)
        self.w0_fixed = torch.zeros((self.R0, self.obs_dim), dtype=torch.float32, device=self.device)
        self.b0_fixed = torch.zeros(self.R0, dtype=torch.float32, device=self.device)
        self.w2_fixed = torch.zeros((self.R2, self.R0), dtype=torch.float32, device=self.device)
        self.b2_fixed = torch.zeros(self.R2, dtype=torch.float32, device=self.device)
        self.w4_fixed = torch.zeros((self.R4, self.R2), dtype=torch.float32, device=self.device)
        self.b4_fixed = torch.zeros(self.R4, dtype=torch.float32, device=self.device)

        if self.has_registers:
            assert circuit is not None
            assert len(circuit.l0_inputs) == self.R0, f"l0_inputs len {len(circuit.l0_inputs)} != R0={self.R0}"
            if circuit.w0_prior is not None:
                self.w0_fixed.copy_(circuit.w0_prior.to(self.device))
            if circuit.b0_prior is not None:
                self.b0_fixed.copy_(circuit.b0_prior.to(self.device))

            if circuit.w2_prior is not None:
                self.w2_fixed.copy_(circuit.w2_prior.to(self.device))
            else:
                # Default gentle pass-through identity wiring
                m = min(self.R2, self.R0)
                self.w2_fixed[:m, :m] = torch.eye(m, device=self.device) * 0.8
            if circuit.b2_prior is not None:
                self.b2_fixed.copy_(circuit.b2_prior.to(self.device))

            if circuit.w4_prior is not None:
                self.w4_fixed.copy_(circuit.w4_prior.to(self.device))
            else:
                m = min(self.R4, self.R2)
                self.w4_fixed[:m, :m] = torch.eye(m, device=self.device) * 0.8
            if circuit.b4_prior is not None:
                self.b4_fixed.copy_(circuit.b4_prior.to(self.device))

            if circuit.train_l0:
                for row_i, cols in enumerate(circuit.l0_inputs):
                    if not cols:
                        continue
                    cols_t = torch.tensor(cols, dtype=torch.long, device=self.device)
                    self.l0_slices.append((row_i, cols_t, offset, offset + len(cols)))
                    for c in cols:
                        init_vals.append(float(self.w0_fixed[row_i, c].item()))
                        scales.append(readout.scale_l0)
                    offset += len(cols)
                self.l0_b_slice = (offset, offset + self.R0)
                for row_i in range(self.R0):
                    init_vals.append(float(self.b0_fixed[row_i].item()))
                    scales.append(readout.scale_l0)
                offset += self.R0

            if circuit.train_l2:
                mask2 = circuit.w2_mask.to(self.device) if circuit.w2_mask is not None else torch.ones((self.R2, self.R0), dtype=torch.bool, device=self.device)
                rr2, cc2 = torch.where(mask2)
                n2 = len(rr2)
                self.l2_w_idx = (rr2, cc2, offset, offset + n2)
                for r_i, c_i in zip(rr2.tolist(), cc2.tolist()):
                    init_vals.append(float(self.w2_fixed[r_i, c_i].item()))
                    scales.append(readout.scale_l2)
                offset += n2
                self.l2_b_slice = (offset, offset + self.R2)
                for r_i in range(self.R2):
                    init_vals.append(float(self.b2_fixed[r_i].item()))
                    scales.append(readout.scale_l2)
                offset += self.R2

            if circuit.train_l4:
                mask4 = circuit.w4_mask.to(self.device) if circuit.w4_mask is not None else torch.ones((self.R4, self.R2), dtype=torch.bool, device=self.device)
                rr4, cc4 = torch.where(mask4)
                n4 = len(rr4)
                self.l4_w_idx = (rr4, cc4, offset, offset + n4)
                for r_i, c_i in zip(rr4.tolist(), cc4.tolist()):
                    init_vals.append(float(self.w4_fixed[r_i, c_i].item()))
                    scales.append(readout.scale_l4)
                offset += n4
                self.l4_b_slice = (offset, offset + self.R4)
                for r_i in range(self.R4):
                    init_vals.append(float(self.b4_fixed[r_i].item()))
                    scales.append(readout.scale_l4)
                offset += self.R4

            # Reclaimed R4 -> action channels readout (INITIALIZED TO 0.0 for exact u=0 parity!)
            n_wsp_h = self.n_channels * self.R4
            self.w6_wsp_slice = (offset, offset + n_wsp_h)
            init_vals.extend([0.0] * n_wsp_h)
            scales.extend([readout.scale_wsp_head] * n_wsp_h)
            offset += n_wsp_h

        # Top-K existing mlp.4 -> action channels readout deltas (INITIALIZED TO 0.0!)
        if self.top_k > 0:
            n_ex = self.n_channels * self.top_k
            self.w6_ex_slice = (offset, offset + n_ex)
            init_vals.extend([0.0] * n_ex)
            scales.extend([readout.scale_existing_head] * n_ex)
            offset += n_ex

        # Action channel bias deltas (INITIALIZED TO 0.0!)
        if readout.tune_bias:
            self.b6_slice = (offset, offset + self.n_channels)
            init_vals.extend([0.0] * self.n_channels)
            scales.extend([readout.scale_bias] * self.n_channels)
            offset += self.n_channels

        self.dim = offset
        self.theta0 = torch.tensor(init_vals, dtype=torch.float32, device=self.device)
        self.scales = torch.tensor(scales, dtype=torch.float32, device=self.device)

        # Precompute channel projection matrix [act_dim, n_channels] for vectorized unpacking
        C_mat = torch.zeros((self.act_dim, self.n_channels), dtype=torch.float32, device=self.device)
        for ci, pairs in enumerate(self.channels):
            for ji, sgn in pairs:
                C_mat[ji, ci] = sgn
        self.C_mat = C_mat  # [29, n_channels]

    @torch.no_grad()
    def unpack_batched(self, u: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Unpack u [P, D] into batched parameter tensors for forward_batched."""
        P = u.shape[0]
        th = self.theta0.unsqueeze(0) + u * self.scales.unsqueeze(0)

        W0_wsp = b0_wsp = W2_wsp = b2_wsp = W4_wsp = b4_wsp = None
        if self.has_registers:
            W0_wsp = self.w0_fixed.unsqueeze(0).expand(P, -1, -1).clone()
            b0_wsp = self.b0_fixed.unsqueeze(0).expand(P, -1).clone()
            for row_i, cols_t, s0, s1 in self.l0_slices:
                W0_wsp[:, row_i, cols_t] = th[:, s0:s1]
            if self.l0_b_slice is not None:
                b0_wsp = th[:, self.l0_b_slice[0]:self.l0_b_slice[1]]

            W2_wsp = self.w2_fixed.unsqueeze(0).expand(P, -1, -1).clone()
            b2_wsp = self.b2_fixed.unsqueeze(0).expand(P, -1).clone()
            if self.l2_w_idx is not None:
                rr2, cc2, s0, s1 = self.l2_w_idx
                W2_wsp[:, rr2, cc2] = th[:, s0:s1]
            if self.l2_b_slice is not None:
                b2_wsp = th[:, self.l2_b_slice[0]:self.l2_b_slice[1]]

            W4_wsp = self.w4_fixed.unsqueeze(0).expand(P, -1, -1).clone()
            b4_wsp = self.b4_fixed.unsqueeze(0).expand(P, -1).clone()
            if self.l4_w_idx is not None:
                rr4, cc4, s0, s1 = self.l4_w_idx
                W4_wsp[:, rr4, cc4] = th[:, s0:s1]
            if self.l4_b_slice is not None:
                b4_wsp = th[:, self.l4_b_slice[0]:self.l4_b_slice[1]]

        W6 = self.W6_base.unsqueeze(0).expand(P, -1, -1).clone()
        b6 = self.b6_base.unsqueeze(0).expand(P, -1).clone()

        if self.w6_wsp_slice is not None:
            w_ch = th[:, self.w6_wsp_slice[0]:self.w6_wsp_slice[1]].reshape(P, self.n_channels, self.R4)
            # Project channels -> 29 joints: [29, n_ch] @ [P, n_ch, R4] -> [P, 29, R4]
            w_full = torch.einsum("ac,pcr->par", self.C_mat, w_ch)
            W6[:, :, self.r4_t] = w_full

        if self.w6_ex_slice is not None:
            d_ch = th[:, self.w6_ex_slice[0]:self.w6_ex_slice[1]].reshape(P, self.n_channels, self.top_k)
            d_full = torch.einsum("ac,pck->pak", self.C_mat, d_ch)
            W6[:, :, self.top_h4_idx] = W6[:, :, self.top_h4_idx] + d_full

        if self.b6_slice is not None:
            db_ch = th[:, self.b6_slice[0]:self.b6_slice[1]]  # [P, n_ch]
            b6 = b6 + db_ch @ self.C_mat.T

        return {
            "W0_wsp": W0_wsp, "b0_wsp": b0_wsp,
            "W2_wsp": W2_wsp, "b2_wsp": b2_wsp,
            "W4_wsp": W4_wsp, "b4_wsp": b4_wsp,
            "W6": W6, "b6": b6,
        }

    @torch.no_grad()
    def forward_batched(self, obs_pk: torch.Tensor, mats: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """obs_pk: [P, K, obs_dim] -> actions [P, K, 29]. Bit-exact to materialize_actor!"""
        xn = self.base.normalize(obs_pk)  # [P, K, obs_dim]

        h0_base = F.elu(F.linear(xn, self.W0_base, self.b0_base), alpha=1.0)
        h2_base = F.elu(F.linear(h0_base, self.W2_base, self.b2_base), alpha=1.0)
        h4 = F.elu(F.linear(h2_base, self.W4_base, self.b4_base), alpha=1.0)

        if self.has_registers:
            W0_w, b0_w = mats["W0_wsp"], mats["b0_wsp"]
            W2_w, b2_w = mats["W2_wsp"], mats["b2_wsp"]
            W4_w, b4_w = mats["W4_wsp"], mats["b4_wsp"]
            assert W0_w is not None and b0_w is not None
            assert W2_w is not None and b2_w is not None
            assert W4_w is not None and b4_w is not None
            h0_w = F.elu(torch.bmm(xn, W0_w.transpose(1, 2)) + b0_w.unsqueeze(1), alpha=1.0)
            h2_w = F.elu(torch.bmm(h0_w, W2_w.transpose(1, 2)) + b2_w.unsqueeze(1), alpha=1.0)
            h4_w = F.elu(torch.bmm(h2_w, W4_w.transpose(1, 2)) + b4_w.unsqueeze(1), alpha=1.0)
            # Zero-cross-talk: W2_base[:, r0]==0 and W4_base[:, r2]==0, so h4[:, :, r4] gets ONLY h4_w!
            h4[:, :, self.r4_t] = h4_w

        W6, b6 = mats["W6"], mats["b6"]
        assert W6 is not None and b6 is not None
        return torch.bmm(h4, W6.transpose(1, 2)) + b6.unsqueeze(1)

    @torch.no_grad()
    def materialize_actor(self, u_single: torch.Tensor) -> G1Actor:
        """Fold a single vector u [D] back into a standard G1Actor with zero architecture changes."""
        actor = copy.deepcopy(self.base)
        mats = self.unpack_batched(u_single.to(self.device).unsqueeze(0))

        W0 = self.W0_base.clone()
        b0 = self.b0_base.clone()
        W2 = self.W2_base.clone()
        b2 = self.b2_base.clone()
        W4 = self.W4_base.clone()
        b4 = self.b4_base.clone()

        if self.has_registers:
            W0[self.r0_t] = mats["W0_wsp"][0]
            b0[self.r0_t] = mats["b0_wsp"][0]
            for i_r, r_idx in enumerate(self.r2):
                W2[r_idx, self.r0_t] = mats["W2_wsp"][0, i_r]
            b2[self.r2_t] = mats["b2_wsp"][0]
            for i_r, r_idx in enumerate(self.r4):
                W4[r_idx, self.r2_t] = mats["W4_wsp"][0, i_r]
            b4[self.r4_t] = mats["b4_wsp"][0]

        lin = self.lin
        actor.linear(lin[0]).weight.copy_(W0)
        actor.linear(lin[0]).bias.copy_(b0)
        actor.linear(lin[1]).weight.copy_(W2)
        actor.linear(lin[1]).bias.copy_(b2)
        actor.linear(lin[2]).weight.copy_(W4)
        actor.linear(lin[2]).bias.copy_(b4)
        actor.linear(lin[3]).weight.copy_(mats["W6"][0])
        actor.linear(lin[3]).bias.copy_(mats["b6"][0])
        return actor

    @torch.no_grad()
    def verify_parity(self, obs_test: torch.Tensor | None = None, tol: float = 1e-5) -> dict[str, float]:
        """Assert bit-exact parity for:
          1) u=0 matches folded base actor
          2) random u: forward_batched matches materialize_actor
        """
        if obs_test is None:
            obs_test = torch.randn((16, self.obs_dim), device=self.device)
        else:
            obs_test = obs_test.to(self.device).float()[:32]

        # 1. u = 0 parity against base folded actor
        u0 = torch.zeros(self.dim, device=self.device)
        a0_bat = self.forward_batched(obs_test.unsqueeze(0), self.unpack_batched(u0.unsqueeze(0)))[0]
        a0_base = self.base(obs_test)
        err_u0 = float((a0_bat - a0_base).abs().max().item())

        # 2. random u parity: forward_batched vs materialize_actor
        u_rand = torch.randn(self.dim, device=self.device) * 0.3
        a_bat = self.forward_batched(obs_test.unsqueeze(0), self.unpack_batched(u_rand.unsqueeze(0)))[0]
        a_mat = self.materialize_actor(u_rand)(obs_test)
        err_mat = float((a_bat - a_mat).abs().max().item())

        if err_u0 >= tol or err_mat >= tol:
            raise AssertionError(f"G1WSPSubspace parity failed! err_u0={err_u0:.3e}, err_mat={err_mat:.3e}")
        return {"err_u0": err_u0, "err_mat": err_mat}
