"""Core utilities for Weight-Space Programming (WSP) on Unitree G1-29 rsl_rl policies.

Handles:
  - Loading/inspecting standard rsl_rl MLPModel checkpoints (512-256-128-29 and 1024-512-256-29)
  - Exact EmpiricalNormalization coordinate algebra (no LayerNorm!)
  - ELU circuit compilation primitives (threshold gates, zero-leakage step pairs, active-high shifts)
  - Fast CPU ONNX export matching MjlabOnPolicyRunner.export_policy_to_onnx (<1e-6 parity)
  - Semantic observation layout & G1-29 joint groups / L-R mirror symmetry maps
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_NORM = 1e-2  # rsl_rl.modules.normalization.EmpiricalNormalization default eps

JOINTS = [
    "left_hip_pitch_joint",       # 0
    "left_hip_roll_joint",        # 1
    "left_hip_yaw_joint",         # 2
    "left_knee_joint",            # 3
    "left_ankle_pitch_joint",     # 4
    "left_ankle_roll_joint",      # 5
    "right_hip_pitch_joint",      # 6
    "right_hip_roll_joint",       # 7
    "right_hip_yaw_joint",        # 8
    "right_knee_joint",           # 9
    "right_ankle_pitch_joint",    # 10
    "right_ankle_roll_joint",     # 11
    "waist_yaw_joint",            # 12
    "waist_roll_joint",           # 13
    "waist_pitch_joint",          # 14
    "left_shoulder_pitch_joint",  # 15
    "left_shoulder_roll_joint",   # 16
    "left_shoulder_yaw_joint",    # 17
    "left_elbow_joint",           # 18
    "left_wrist_roll_joint",      # 19
    "left_wrist_pitch_joint",     # 20
    "left_wrist_yaw_joint",       # 21
    "right_shoulder_pitch_joint", # 22
    "right_shoulder_roll_joint",  # 23
    "right_shoulder_yaw_joint",   # 24
    "right_elbow_joint",          # 25
    "right_wrist_roll_joint",     # 26
    "right_wrist_pitch_joint",    # 27
    "right_wrist_yaw_joint",      # 28
]

JOINT_GROUPS: dict[str, list[int]] = {
    "left_leg": [0, 1, 2, 3, 4, 5],
    "right_leg": [6, 7, 8, 9, 10, 11],
    "legs": list(range(0, 12)),
    "waist": [12, 13, 14],
    "left_arm": list(range(15, 22)),
    "right_arm": list(range(22, 29)),
    "arms": list(range(15, 29)),
    "arms_waist": list(range(12, 29)),
    "wrists": [19, 20, 21, 26, 27, 28],
    "sagittal_legs": [0, 3, 4, 6, 9, 10],
    "sagittal_legs_waist": [0, 3, 4, 6, 9, 10, 14],
    "sagittal_full": [0, 3, 4, 6, 9, 10, 14, 15, 18, 22, 25],
    "lateral_legs": [1, 2, 5, 7, 8, 11],
    "tuck_clearance": [1, 2, 7, 8, 16, 17, 23, 24],
    "flip_sym": [0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 14, 15, 16, 18, 22, 23, 25],
    "all": list(range(29)),
}

# (left_idx, right_idx, mirror_sign): for symmetric sagittal motion, right_delta = sign * left_delta
# Verified against G1-29 URDF & default_joint_pos in policy.json.
LR_PAIRS: list[tuple[int, int, float]] = [
    (0, 6, +1.0),   # hip_pitch
    (1, 7, -1.0),   # hip_roll
    (2, 8, -1.0),   # hip_yaw
    (3, 9, +1.0),   # knee
    (4, 10, +1.0),  # ankle_pitch
    (5, 11, -1.0),  # ankle_roll
    (15, 22, +1.0), # shoulder_pitch
    (16, 23, -1.0), # shoulder_roll
    (17, 24, -1.0), # shoulder_yaw
    (18, 25, +1.0), # elbow
    (19, 26, -1.0), # wrist_roll
    (20, 27, +1.0), # wrist_pitch
    (21, 28, -1.0), # wrist_yaw
]
CENTER_JOINTS = [12, 13, 14]  # waist yaw, roll, pitch (14 is symmetric sagittal)


@dataclass
class ObsLayout:
    """Semantic slice map parsed from policy.json."""

    total_dim: int
    terms: dict[str, tuple[int, int]]  # name -> (start, size)
    order: list[str]
    meta: dict[str, Any]

    @classmethod
    def from_policy_json(cls, path: Path | str) -> "ObsLayout":
        meta = json.loads(Path(path).read_text())
        terms = {}
        order = []
        for item in meta["observation"]:
            name = item["name"]
            terms[name] = (int(item["start"]), int(item["size"]))
            order.append(name)
        return cls(total_dim=int(meta["observation_size"]), terms=terms, order=order, meta=meta)

    def sl(self, name: str) -> slice:
        s, n = self.terms[name]
        return slice(s, s + n)

    def idx(self, name: str, sub: int | list[int] | slice | None = None) -> list[int]:
        s, n = self.terms[name]
        if sub is None:
            return list(range(s, s + n))
        if isinstance(sub, int):
            return [s + sub]
        if isinstance(sub, slice):
            return list(range(s, s + n))[sub]
        return [s + int(i) for i in sub]

    def feature_name(self, col: int) -> str:
        """Human-readable label for a single observation index."""
        for name in self.order:
            s, n = self.terms[name]
            if s <= col < s + n:
                off = col - s
                if name == "command":
                    if off < 29:
                        return f"cmd_q[{JOINTS[off]}]"
                    return f"cmd_dq[{JOINTS[off - 29]}]"
                if name == "joint_pos":
                    return f"q[{JOINTS[off]}]"
                if name == "joint_vel":
                    return f"dq[{JOINTS[off]}]"
                if name == "actions":
                    return f"prev_a[{JOINTS[off]}]"
                if name == "motion_anchor_pos_b":
                    return f"anchor_pos_{'xyz'[off]}"
                if name == "motion_anchor_ori_b":
                    return f"anchor_ori[{off}]"
                if name == "base_lin_vel":
                    return f"lin_vel_{'xyz'[off]}"
                if name == "base_ang_vel":
                    return f"ang_vel_{'xyz'[off]}"
                if name == "preview":
                    frames = self.meta.get("preview_frames", [5, 10, 20])
                    stride = n // len(frames)
                    fi, r = divmod(off, stride)
                    f_tag = f"prev+{frames[fi]}"
                    if r < 29:
                        return f"{f_tag}.q[{JOINTS[r]}]"
                    extra = ["pelvis_z", "pelvis_vx", "pelvis_vy", "l_ankle_z", "r_ankle_z"]
                    return f"{f_tag}.{extra[r - 29]}"
                if name == "flip_preview":
                    frames = self.meta.get("flip_preview_frames", [5, 10, 20])
                    stride = n // len(frames)
                    fi, r = divmod(off, stride)
                    f_tag = f"fprev+{frames[fi]}"
                    if r < 29:
                        return f"{f_tag}.q[{JOINTS[r]}]"
                    extra = ["pelvis_z", "gx", "gy", "gz", "vx", "vy", "vz", "wx", "wy", "wz"]
                    return f"{f_tag}.{extra[r - 29]}"
                return f"{name}[{off}]"
        return f"obs[{col}]"


class G1Actor(nn.Module):
    """Exact standalone PyTorch mirror of rsl_rl's MLPModel + EmpiricalNormalization."""

    def __init__(self, hidden_dims: tuple[int, ...], obs_dim: int, act_dim: int = 29, eps: float = EPS_NORM):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dims = tuple(hidden_dims)
        self.eps = eps

        self.register_buffer("obs_mean", torch.zeros(1, obs_dim))
        self.register_buffer("obs_std", torch.ones(1, obs_dim))

        layers: list[nn.Module] = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ELU(alpha=1.0))
            in_d = h
        layers.append(nn.Linear(in_d, act_dim))
        self.mlp = nn.Sequential(*layers)

    @property
    def linear_indices(self) -> list[int]:
        """Sequential indices of Linear layers (e.g. [0, 2, 4, 6])."""
        return [i for i, m in enumerate(self.mlp) if isinstance(m, nn.Linear)]

    @property
    def hidden_linear_indices(self) -> list[int]:
        return self.linear_indices[:-1]

    @property
    def readout_index(self) -> int:
        return self.linear_indices[-1]

    def linear(self, idx: int) -> nn.Linear:
        m = self.mlp[idx]
        assert isinstance(m, nn.Linear)
        return m

    @classmethod
    def from_actor_state_dict(cls, asd: dict[str, torch.Tensor]) -> "G1Actor":
        lin_keys = sorted(
            [int(k.split(".")[1]) for k in asd if k.startswith("mlp.") and k.endswith(".weight")]
        )
        obs_dim = int(asd[f"mlp.{lin_keys[0]}.weight"].shape[1])
        act_dim = int(asd[f"mlp.{lin_keys[-1]}.weight"].shape[0])
        hidden_dims = tuple(int(asd[f"mlp.{i}.weight"].shape[0]) for i in lin_keys[:-1])
        actor = cls(hidden_dims=hidden_dims, obs_dim=obs_dim, act_dim=act_dim)
        with torch.no_grad():
            actor.obs_mean.copy_(asd["obs_normalizer._mean"].float())
            actor.obs_std.copy_(asd["obs_normalizer._std"].float())
            for i in lin_keys:
                actor.linear(i).weight.copy_(asd[f"mlp.{i}.weight"].float())
                actor.linear(i).bias.copy_(asd[f"mlp.{i}.bias"].float())
        actor.eval()
        return actor

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path | str, device: str | torch.device = "cpu") -> tuple["G1Actor", dict[str, Any]]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        actor = cls.from_actor_state_dict(ckpt["actor_state_dict"]).to(device)
        return actor, ckpt

    def write_into_checkpoint(self, base_ckpt: dict[str, Any]) -> dict[str, Any]:
        """Return a deep copy of base_ckpt with updated actor MLP weights (critic/normalizer/std preserved)."""
        ckpt = copy.deepcopy(base_ckpt)
        asd = ckpt["actor_state_dict"]
        for i in self.linear_indices:
            asd[f"mlp.{i}.weight"] = self.linear(i).weight.detach().cpu().to(asd[f"mlp.{i}.weight"].dtype).clone()
            asd[f"mlp.{i}.bias"] = self.linear(i).bias.detach().cpu().to(asd[f"mlp.{i}.bias"].dtype).clone()
        return ckpt

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.obs_mean) / (self.obs_std + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.normalize(x))

    def forward_with_internals(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Return (actions, pre_activations [z0, z2, z4], post_activations [h0, h2, h4])."""
        h = self.normalize(x)
        zs, hs = [], []
        for idx in self.hidden_linear_indices:
            z = F.linear(h, self.linear(idx).weight, self.linear(idx).bias)
            h = F.elu(z, alpha=1.0)
            zs.append(z)
            hs.append(h)
        out = F.linear(h, self.linear(self.readout_index).weight, self.linear(self.readout_index).bias)
        return out, zs, hs

    # --- Exact coordinate algebra (no LayerNorm!) ---
    def xn_val(self, col: int, raw_v: float) -> float:
        m = float(self.obs_mean[0, col].item())
        s = float(self.obs_std[0, col].item()) + self.eps
        return (raw_v - m) / s

    def xn_slope(self, col: int) -> float:
        s = float(self.obs_std[0, col].item()) + self.eps
        return 1.0 / s


def delu(z: torch.Tensor) -> torch.Tensor:
    """Exact derivative of ELU(alpha=1.0): 1 for z > 0, exp(z) for z <= 0."""
    return torch.where(z > 0.0, torch.ones_like(z), torch.exp(torch.clamp(z, max=0.0)))


def compile_threshold_gate(
    actor: G1Actor,
    col: int,
    threshold: float,
    sharpness: float = 4.0,
    greater: bool = True,
) -> tuple[float, float]:
    """Return (weight_col, bias) for a single-feature ELU gate raw[col] > threshold (or < if greater=False).

    At raw[col] == threshold, pre-activation z == 0 (ELU(0) = 0).
    Above threshold by delta, z == +sharpness * delta (linear!).
    Far below threshold, ELU(z) -> -1 (remember ELU's -1 baseline!).
    """
    sgn = +1.0 if greater else -1.0
    w = sgn * sharpness / actor.xn_slope(col)
    b = -w * actor.xn_val(col, threshold)
    return w, b


def compile_elu_ramp_pair(
    actor: G1Actor,
    col: int,
    t_lo: float,
    t_hi: float,
    sharpness: float = 4.0,
    greater: bool = True,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compile a pair of mlp.0 neurons (n_lo, n_hi) whose difference (h_lo - h_hi) is a clean
    zero-leakage saturating ramp:
      - identically ~0 when OFF (both saturated at -1, so (-1) - (-1) = 0!)
      - rises linearly between t_lo and t_hi
      - saturates at sharpness * |t_hi - t_lo| when ON.
    """
    w1, b1 = compile_threshold_gate(actor, col, t_lo, sharpness=sharpness, greater=greater)
    w2, b2 = compile_threshold_gate(actor, col, t_hi, sharpness=sharpness, greater=greater)
    return (w1, b1), (w2, b2)


def export_actor_to_onnx(
    actor: G1Actor,
    out_dir: Path | str,
    policy_json_src: Path | str | None = None,
    checkpoint_name: str = "wsp_model.pt",
    sample_obs: torch.Tensor | np.ndarray | None = None,
    verify: bool = True,
) -> float:
    """Fast CPU ONNX export matching rsl_rl's _OnnxMLPModel input/output contract ('obs' -> 'actions').

    Returns max absolute difference between ONNX Runtime and PyTorch on sample_obs (or random obs).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_cpu = copy.deepcopy(actor).to("cpu").eval()
    onnx_path = out_dir / "policy.onnx"
    dummy = torch.zeros((1, actor_cpu.obs_dim), dtype=torch.float32)

    torch.onnx.export(
        actor_cpu,
        (dummy,),
        str(onnx_path),
        export_params=True,
        opset_version=18,
        verbose=False,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},
        dynamo=False,
    )

    if policy_json_src is not None:
        meta = json.loads(Path(policy_json_src).read_text())
        meta["checkpoint"] = checkpoint_name
        (out_dir / "policy.json").write_text(json.dumps(meta, indent=1))

    max_diff = 0.0
    if verify:
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        if sample_obs is None:
            xs = np.random.default_rng(0).standard_normal((8, actor_cpu.obs_dim)).astype(np.float32)
        else:
            xs = np.asarray(sample_obs.detach().cpu() if torch.is_tensor(sample_obs) else sample_obs, dtype=np.float32)
            if xs.ndim == 1:
                xs = xs[None, :]
            xs = xs[: min(32, len(xs))]
        with torch.inference_mode():
            pt_out = actor_cpu(torch.from_numpy(xs)).numpy()
        # Run one sample at a time since dynamic_axes={} fixes batch size = 1 (matching rsl_rl)
        ort_out = np.vstack([sess.run(None, {"obs": x[None, :]})[0] for x in xs])
        max_diff = float(np.abs(pt_out - ort_out).max())
        if max_diff >= 1e-4:
            raise AssertionError(f"ONNX export parity failed: max_diff={max_diff:.3e}")
    return max_diff


def effective_rank(mat: torch.Tensor) -> float:
    """Roy & Vetterli effective rank: exp(H(normalized singular values))."""
    s = torch.linalg.svdvals(mat.float())
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent).item())


def compute_elu_neuron_impacts(
    actor: G1Actor,
    obs: torch.Tensor,
    max_samples: int = 2048,
) -> dict[str, torch.Tensor]:
    """Compute exact ELU downstream impact per neuron for every hidden layer.

    For layer l, propagates Jacobian from output actions [29] back to h_l using exact dELU(z),
    then multiplies mean |d(out)/d(h_l)| by std(h_l) and sums over the 29 action dimensions.
    """
    actor.eval()
    device = next(actor.parameters()).device
    X = obs.to(device).float()
    if len(X) > max_samples:
        idx = torch.linspace(0, len(X) - 1, max_samples, device=device).long()
        X = X[idx]

    with torch.no_grad():
        _, zs, hs = actor.forward_with_internals(X)
        lin_idx = actor.linear_indices
        # Start at readout W_out: [29, H_last]
        W_out = actor.linear(lin_idx[-1]).weight  # [A, H_last]
        impacts: dict[str, torch.Tensor] = {}

        # J_h has shape [N, A, H_l] = d(actions) / d(h_l)
        J_h = W_out.unsqueeze(0).expand(len(X), -1, -1)
        for li in range(len(hs) - 1, -1, -1):
            layer_name = f"mlp.{lin_idx[li]}"
            h_std = hs[li].std(dim=0)  # [H_l]
            imp = (J_h.abs().mean(dim=0) * h_std.unsqueeze(0)).sum(dim=0)  # [H_l]
            impacts[layer_name] = imp.cpu()
            if li > 0:
                dz = delu(zs[li])  # [N, H_l]
                W_cur = actor.linear(lin_idx[li]).weight  # [H_l, H_{l-1}]
                # d(actions)/d(z_l) = J_h * dz[:, None, :]
                J_z = J_h * dz.unsqueeze(1)
                # d(actions)/d(h_{l-1}) = J_z @ W_cur
                J_h = torch.matmul(J_z, W_cur)
        return impacts
