from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class Padder:
    """Right-pad T dimension to be divisible by q, track unpad length."""
    def __init__(self, q: int):
        self.q = q
        self.pad = 0

    def pad_right(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, T)
        B, N, T = x.shape
        if T % self.q == 0:
            self.pad = 0
            return x
        need = ((T + self.q - 1) // self.q) * self.q - T
        self.pad = need
        return F.pad(x, (0, need), mode="replicate")

    def unpad_right(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return x
        return x[..., :-self.pad]


class RevIN(nn.Module):
    def __init__(self, num_nodes: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, num_nodes, 1))
            self.beta = nn.Parameter(torch.zeros(1, num_nodes, 1))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._mu = x.mean(dim=-1, keepdim=True)
            self._std = x.var(dim=-1, unbiased=False, keepdim=True).add(self.eps).sqrt()
            x = (x - self._mu) / self._std
            if self.affine:
                x = x * self.gamma + self.beta
            return x
        elif mode == "denorm":
            if self.affine:
                x = (x - self.beta) / (self.gamma + 1e-12)
            x = x * self._std + self._mu
            return x
        else:
            raise ValueError("mode must be 'norm' or 'denorm'")


class Patchify(nn.Module):
    def __init__(self, patch_len: int):
        super().__init__()
        self.q = patch_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,N,T) -> (B,N,m,q)
        B, N, T = x.shape
        m = T // self.q
        x = x.view(B, N, m, self.q)
        return x


class Unpatchify(nn.Module):
    def __init__(self, patch_len: int):
        super().__init__()
        self.q = patch_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,N,m,q) -> (B,N,T)
        B, N, m, q = x.shape
        assert q == self.q
        return x.reshape(B, N, m * q)


class PatchMLP(nn.Module):
    def __init__(self, q: int, hidden_scale: float = 2.0, dropout: float = 0.0):
        super().__init__()
        d = q
        h = int(hidden_scale * d)
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,N,m,q)
        return self.net(x)


class AttentionGraphMLP(nn.Module):
    """Lightweight attention over graph neighbors on patch tokens."""
    def __init__(self, q: int, heads: int = 2, dropout: float = 0.0):
        super().__init__()
        self.q = q
        self.h = heads
        d = q
        dk = max(16, d // 2)
        self.q_proj = nn.Linear(d, dk * heads)
        self.k_proj = nn.Linear(d, dk * heads)
        self.v_proj = nn.Linear(d, d * heads)
        self.out = nn.Linear(d * heads, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, m, q = x.shape
        H = self.h
        Q = self.q_proj(x).view(B, N, m, H, -1)
        K = self.k_proj(x).view(B, N, m, H, -1)
        V = self.v_proj(x).view(B, N, m, H, -1)
        Qr = Q.permute(0, 2, 3, 1, 4)  # (B,m,H,N,dk)
        Kr = K.permute(0, 2, 3, 1, 4)
        Vr = V.permute(0, 2, 3, 1, 4)  # (B,m,H,N,d)
        logits = torch.einsum("bmhid,bmHjd->bmhij", Qr, Kr) / math.sqrt(Qr.shape[-1])
        if A is not None:
            mask = (A == 0)[None, None, None, :, :]
            logits = logits.masked_fill(mask, -1e9)
        attn = F.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum("bmhij,bmHjd->bmhid", attn, Vr)
        out = out.permute(0, 3, 1, 2, 4).contiguous().view(B, N, m, -1)
        out = self.out(out)
        return out


class CrossChannelAttention(nn.Module):
    def __init__(self, q_lane: int, q_road: int, heads: int = 2, dropout: float = 0.0):
        super().__init__()
        dk = max(16, q_lane // 2)
        self.h = heads
        self.q_proj = nn.Linear(q_lane, dk * heads)
        self.k_proj = nn.Linear(q_road, dk * heads)
        self.v_proj = nn.Linear(q_road, q_lane * heads)
        self.out = nn.Linear(q_lane * heads, q_lane)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_lane: torch.Tensor, mem_road: torch.Tensor) -> torch.Tensor:
        B, NL, m, qL = x_lane.shape
        _, NR, _, qR = mem_road.shape
        H = self.h
        Q = self.q_proj(x_lane).view(B, NL, m, H, -1)
        K = self.k_proj(mem_road).view(B, NR, m, H, -1)
        V = self.v_proj(mem_road).view(B, NR, m, H, qL)
        Qr = Q.permute(0, 2, 3, 1, 4)
        Kr = K.permute(0, 2, 3, 1, 4)
        Vr = V.permute(0, 2, 3, 1, 4)
        logits = torch.einsum("bmhid,bmHjd->bmhij", Qr, Kr) / math.sqrt(Qr.shape[-1])
        attn = F.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum("bmhij,bmHjd->bmhid", attn, Vr)
        out = out.permute(0, 3, 1, 2, 4).contiguous().view(B, NL, m, H * qL)
        out = self.out(out)
        return out

class SharedEncoderBlock(nn.Module):
    def __init__(self, q: int, heads: int = 2, dropout: float = 0.0):
        super().__init__()
        self.patch_mlp = PatchMLP(q=q, hidden_scale=2.0, dropout=dropout)
        self.agmlp = AttentionGraphMLP(q=q, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(q)
        self.norm2 = nn.LayerNorm(q)

    def forward(self, x: torch.Tensor, A: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.patch_mlp(self.norm1(x))
        x = x + self.agmlp(self.norm2(x), A=A)
        return x


class SharedEncoder(nn.Module):
    def __init__(self, q: int, depth: int = 3, heads: int = 2, dropout: float = 0.0, cross_at: int = 1):
        super().__init__()
        self.blocks = nn.ModuleList([SharedEncoderBlock(q, heads, dropout) for _ in range(depth)])
        self.cross_at = cross_at
        self.norm = nn.LayerNorm(q)

    def forward(self,
                x_road: torch.Tensor,
                x_lane: torch.Tensor,
                A_road: Optional[torch.Tensor],
                A_lane: Optional[torch.Tensor],
                cross_attn: Optional[CrossChannelAttention] = None,
                gate: Optional[torch.Tensor] = None,     # [A.2] 新增门控参数
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        xr, xl = x_road, x_lane
        for li, blk in enumerate(self.blocks):
            xr = blk(xr, A_road)
            xl = blk(xl, A_lane)
            if li == self.cross_at and cross_attn is not None:
                gain = 1.0 if gate is None else gate  # [A.2]
                xl = xl + gain * cross_attn(xl, xr)   # [A.2] 加门控
        xr = self.norm(xr)
        xl = self.norm(xl)
        return xr, xl

class TaskAdapter(nn.Module):
    def __init__(self, q: int, ratio: float = 1/8, dropout: float = 0.0, use_vae: bool = False):
        super().__init__()
        d_in = q
        d_mid = max(1, int(d_in * ratio))
        self.use_vae = use_vae
        if use_vae:
            self.fc_mu = nn.Sequential(nn.Linear(d_in, d_mid), nn.GELU(), nn.Linear(d_mid, d_in))
            self.fc_logv = nn.Sequential(nn.Linear(d_in, d_mid), nn.GELU(), nn.Linear(d_mid, d_in))
        else:
            self.net = nn.Sequential(nn.Linear(d_in, d_mid), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mid, d_in))

    def forward(self, x: torch.Tensor):
        if self.use_vae:
            mu = self.fc_mu(x)
            logv = self.fc_logv(x)
            std = torch.exp(0.5 * logv)
            eps = torch.randn_like(std)
            z = mu + eps * std
            kl = 0.5 * (mu.pow(2) + logv.exp() - logv - 1).mean()
            return z, kl
        else:
            return self.net(x), None


class MLPDecoder(nn.Module):
    def __init__(self, q: int, depth: int = 2, hidden_scale: float = 2.0, dropout: float = 0.0):
        super().__init__()
        layers = []
        d = q
        for _ in range(depth):
            layers += [nn.LayerNorm(d), nn.Linear(d, int(hidden_scale * d)), nn.GELU(), nn.Dropout(dropout), nn.Linear(int(hidden_scale * d), d)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

@dataclass
class _CoreCfg:
    patch_len: int = 3
    depth: int = 3
    heads: int = 2
    dropout: float = 0.0
    cross_at: int = 1
    use_vae: bool = False
    dec_depth: int = 2
    dec_hidden_scale: float = 2.0
    pred_len: Optional[int] = None


class _ScgVAECore(nn.Module):
    def __init__(self, seq_len: int, num_nodes_road: int, num_nodes_lane: int,
                 input_dim: int, output_dim: int, horizon: int,
                 cfg: _CoreCfg):
        super().__init__()
        self.cfg = cfg
        q = cfg.patch_len
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.cfg.pred_len = horizon

        # Feature projections
        self.feat_in_r = nn.Linear(input_dim, 1)
        self.feat_in_l = nn.Linear(input_dim, 1)
        self.feat_out_r = nn.Linear(1, output_dim)
        self.feat_out_l = nn.Linear(1, output_dim)

        # Task-private RevIN
        self.revin_r = RevIN(num_nodes_road)
        self.revin_l = RevIN(num_nodes_lane)

        # Patch ops
        self.padder_r = Padder(q)
        self.padder_l = Padder(q)
        self.patch = Patchify(q)
        self.unpatch = Unpatchify(q)

        # Shared encoder & cross-channel
        self.shared_enc = SharedEncoder(q=q, depth=cfg.depth, heads=cfg.heads, dropout=cfg.dropout, cross_at=cfg.cross_at)
        self.cross = CrossChannelAttention(q_lane=q, q_road=q, heads=cfg.heads, dropout=cfg.dropout)

        # [A.2] learnable gate for cross-channel injection
        self.gate_cross = nn.Parameter(torch.tensor(0.1))  # 初值较小，训练可学大/小

        # Adapters & decoders
        self.adapt_r = TaskAdapter(q=q, ratio=1/8, dropout=cfg.dropout, use_vae=cfg.use_vae)
        self.adapt_l = TaskAdapter(q=q, ratio=1/8, dropout=cfg.dropout, use_vae=cfg.use_vae)
        self.dec_r = MLPDecoder(q=q, depth=cfg.dec_depth, hidden_scale=cfg.dec_hidden_scale, dropout=cfg.dropout)
        self.dec_l = MLPDecoder(q=q, depth=cfg.dec_depth, hidden_scale=cfg.dec_hidden_scale, dropout=cfg.dropout)

    def forward(self, xR: torch.Tensor, xL: torch.Tensor,
                A_R: Optional[torch.Tensor] = None, A_L: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # Accept (B,N,T,Cin) or (B,N,T)
        if xR.dim() != 3: xR = self.feat_in_r(xR).squeeze()
        if xL.dim() != 3: xL = self.feat_in_l(xL).squeeze()
        xR = xR.transpose(2,1)
        xL = xL.transpose(2,1)
        B, NR, TR = xR.shape
        _, NL, TL = xL.shape
        assert TR == TL, "Road/Lane T mismatch"

        # RevIN
        xr = self.revin_r(xR, mode="norm")
        xl = self.revin_l(xL, mode="norm")

        # Pad, patchify
        xr = self.padder_r.pad_right(xr)
        xl = self.padder_l.pad_right(xl)
        xr_p = self.patch(xr)
        xl_p = self.patch(xl)

        # Shared encoder with cross-channel injection (gated)
        hR, hL = self.shared_enc(x_road=xr_p, x_lane=xl_p,
                                 A_road=A_R, A_lane=A_L,
                                 cross_attn=self.cross, gate=self.gate_cross)

        # Adapters
        zR, klR = self.adapt_r(hR)
        zL, klL = self.adapt_l(hL)

        # Decode patches
        yR_p = self.dec_r(zR)
        yL_p = self.dec_l(zL)

        # Unpatch & unpad
        yR = self.unpatch(yR_p)
        yL = self.unpatch(yL_p)
        yR = self.padder_r.unpad_right(yR)
        yL = self.padder_l.unpad_right(yL)

        # De-normalize
        yR = self.revin_r(yR, mode="denorm")
        yL = self.revin_l(yL, mode="denorm")

        # Forecast horizon selection
        H = self.cfg.pred_len if self.cfg.pred_len is not None else yR.shape[-1]
        yR = yR[..., -H:]
        yL = yL[..., -H:]

        # Map back to requested output_dim
        yR_o = self.feat_out_r(yR.unsqueeze(-1))  # (B,NR,H,Cout)
        yL_o = self.feat_out_l(yL.unsqueeze(-1))  # (B,NL,H,Cout)

        out = {
            "output_road": yR_o, "output": yL_o,
            "yR": yR, "yL": yL,
        }
        if klR is not None and klL is not None:
            out["kl"] = klR + klL
        return out

    @staticmethod
    def compute_loss(pred: Dict[str, torch.Tensor],
                     tgtR: torch.Tensor, tgtL: torch.Tensor,
                     wR: float = 1.0, wL: float = 1.0, beta_kl: float = 0.0,
                     use_feature_targets: bool = True) -> torch.Tensor:
        if use_feature_targets:
            lossR = F.mse_loss(pred["output_road"], tgtR)
            lossL = F.mse_loss(pred["output"], tgtL)
        else:
            lossR = F.mse_loss(pred["yR"], tgtR)
            lossL = F.mse_loss(pred["yL"], tgtL)
        loss = wR * lossR + wL * lossL
        if beta_kl > 0 and "kl" in pred:
            loss = loss + beta_kl * pred["kl"]
        return loss

class ScgVAE(nn.Module):
    def __init__(self, seq_len: int, num_nodes_road: int, num_nodes_lane: int,
                 input_dim: int, output_dim: int, horizon: int, patch_len: int,
                 *, depth: int = 3, heads: int = 2,
                 dropout: float = 0.0, cross_at: int = 1, use_vae: bool = False):
        super().__init__()
        cfg = _CoreCfg(patch_len=patch_len, depth=depth, heads=heads,
                       dropout=dropout, cross_at=cross_at,
                       use_vae=use_vae, pred_len=horizon)
        self.core = _ScgVAECore(seq_len, num_nodes_road, num_nodes_lane,
                                input_dim, output_dim, horizon, cfg)

    def forward(self, x_road: torch.Tensor, x_lane: torch.Tensor,
                A_R: Optional[torch.Tensor] = None, A_L: Optional[torch.Tensor] = None):
        out = self.core(x_road, x_lane, A_R, A_L)
        road_out = out["output_road"].squeeze()
        lane_out = out["output"].squeeze()
        return road_out, lane_out
