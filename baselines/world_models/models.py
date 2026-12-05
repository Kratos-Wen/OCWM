"""Adapted world models on the pooled V-JEPA 2.1 features (bins of 10 frames) and the per-hand action distributions.

LatentPredictor (in the style of DINO-WM): a causal transformer p(z_{b+1} | z_<=b, a_<=b) on a learned embedding of the frozen
  features (8 layers, width 256, 8 heads, feed-forward 1,024, rotary positions), trained with an L1 loss on the next standardised
  feature; ``trunk`` returns the hidden state h_b and the predicted next feature.
RSSM (in the style of Dreamer): GRU state h (768) and diagonal-Gaussian latent s (64); prior p(s_b | h_b), posterior
  q(s_b | h_b, e(z_b), e(a_b)), transition h_{b+1} = GRU(h_b, f([s_b, a_b])), decoder of the feature; losses: reconstruction L1
  + 0.1 x max(KL(q || p), 1 nat) (``aux_loss``) and the L1 of the predicted next feature.
Both carry a probe with one hidden layer of 512 units that reads the 17 x 3 configuration from the (detached) latent state.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM, N_ACTIONS, N_COMPONENTS = 1664, 138, 17

LATENT = dict(model="latent", d=256, layers=8, heads=8, ffn=1024, dropout=0.1, probe_hidden=512, rope_base=10000.0)
RSSM_CFG = dict(model="rssm", hdim=768, sdim=64, edim=256, adim=256, mlp=512, probe_hidden=512, kl_beta=0.1, free_nats=1.0)


def config(name: str) -> dict:
    """Hyper-parameters of a model ("latent" or "rssm")."""
    return dict(LATENT if name == "latent" else RSSM_CFG)


def make(cfg: dict) -> nn.Module:
    """Instantiate the model of a configuration."""
    return LatentPredictor(cfg) if cfg["model"] == "latent" else RSSM(cfg)


class Block(nn.Module):
    """Pre-norm causal transformer block with rotary positions."""
    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def rope(self, x, cos, sin):
        """Apply the rotary position embedding to queries or keys."""
        x1, x2 = x[..., : self.hd // 2], x[..., self.hd // 2:]
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

    def forward(self, x, cos, sin):
        """One block."""
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(self.rope(q, cos, sin), self.rope(k, cos, sin), v, is_causal=True)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.mlp(self.ln2(x)))


class LatentPredictor(nn.Module):
    """Causal transformer predicting the next feature from past features and actions."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d"]
        self.embed_z = nn.Linear(FEATURE_DIM, d)
        self.embed_a = nn.Linear(2 * N_ACTIONS, d)
        self.in_ln = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["ffn"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.out_ln = nn.LayerNorm(d)
        self.pred = nn.Linear(d, FEATURE_DIM)
        self.probe = nn.Sequential(nn.Linear(d, cfg["probe_hidden"]), nn.GELU(), nn.Linear(cfg["probe_hidden"], N_COMPONENTS * 3))
        hd = d // cfg["heads"]
        self.register_buffer("inv_freq", 1.0 / (cfg["rope_base"] ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)

    def trunk(self, z, a):
        """z (B, L, 1664) standardised features, a (B, L, 2 x 138) -> h (B, L, d), predicted next feature (B, L, 1664)."""
        fr = torch.outer(torch.arange(z.shape[1], device=z.device).float(), self.inv_freq)
        cos, sin = fr.cos()[None, None].to(z.dtype), fr.sin()[None, None].to(z.dtype)
        x = self.in_ln(self.embed_z(z) + self.embed_a(a))
        for b in self.blocks:
            x = b(x, cos, sin)
        h = self.out_ln(x)
        return h, self.pred(h)

    def probe_logits(self, h):
        """(..., 17, 3) configuration logits of the probe from the latent state."""
        return self.probe(h).view(*h.shape[:-1], N_COMPONENTS, 3)


class GRUCell(nn.Module):
    """GRU cell computed in float32."""
    def __init__(self, i, h):
        super().__init__()
        self.gi, self.gh = nn.Linear(i, 3 * h), nn.Linear(h, 3 * h)

    def forward(self, x, h):
        """One block."""
        ir, iz, in_ = self.gi(x).float().chunk(3, -1)
        hr, hz, hn = self.gh(h.to(x.dtype)).float().chunk(3, -1)
        r, u = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        return (1 - u) * torch.tanh(in_ + r * hn) + u * h


class RSSM(nn.Module):
    """Recurrent state-space model with a GRU state and a diagonal-Gaussian latent."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H, S, E, A, M = cfg["hdim"], cfg["sdim"], cfg["edim"], cfg["adim"], cfg["mlp"]
        self.embed_z = nn.Linear(FEATURE_DIM, E)
        self.embed_a = nn.Linear(2 * N_ACTIONS, A)
        self.trans_in = nn.Sequential(nn.Linear(S + A, M), nn.ELU())
        self.gru = GRUCell(M, H)
        self.prior = nn.Sequential(nn.Linear(H, M), nn.ELU(), nn.Linear(M, 2 * S))
        self.post = nn.Sequential(nn.Linear(H + E + A, M), nn.ELU(), nn.Linear(M, 2 * S))
        self.dec = nn.Sequential(nn.Linear(H + S, M), nn.ELU(), nn.Linear(M, FEATURE_DIM))
        self.probe = nn.Sequential(nn.Linear(H + S, cfg["probe_hidden"]), nn.GELU(), nn.Linear(cfg["probe_hidden"], N_COMPONENTS * 3))
        self._aux = None

    @staticmethod
    def gauss(x):
        """(mean, standard deviation) from a stacked parameter vector."""
        mu, raw = x.float().chunk(2, -1)
        return mu, F.softplus(raw) + 0.1

    def trunk(self, z, a):
        """-> posterior latent [h_b, s_b] (B, L, 768 + 64), predicted next feature (B, L, 1664)."""
        B, L, _ = z.shape
        ez, ea = F.elu(self.embed_z(z)), F.elu(self.embed_a(a))
        h = z.new_zeros(B, self.cfg["hdim"], dtype=torch.float32)
        pmu, psd = self.gauss(self.prior(h))
        hs, ss, qm, qs, pm, ps, hn, pn = [], [], [], [], [], [], [], []
        for t in range(L):
            mu, sd = self.gauss(self.post(torch.cat([h, ez[:, t].float(), ea[:, t].float()], -1).to(ez.dtype)))
            s = mu + sd * torch.randn_like(sd) if self.training else mu
            hs.append(h); ss.append(s); qm.append(mu); qs.append(sd); pm.append(pmu); ps.append(psd)
            h = self.gru(self.trans_in(torch.cat([s, ea[:, t].float()], -1).to(ea.dtype)), h)
            pmu, psd = self.gauss(self.prior(h))
            hn.append(h); pn.append(pmu)
        feat = torch.cat([torch.stack(hs, 1), torch.stack(ss, 1)], -1)
        zhat = self.dec(torch.cat([torch.stack(hn, 1), torch.stack(pn, 1)], -1))
        if self.training:
            rec = (self.dec(feat).float() - z.float()).abs().mean(-1)
            q_mu, q_sd, p_mu, p_sd = (torch.stack(v, 1) for v in (qm, qs, pm, ps))
            kl = (torch.log(p_sd / q_sd) + (q_sd ** 2 + (q_mu - p_mu) ** 2) / (2 * p_sd ** 2) - 0.5).sum(-1)
            self._aux = (rec, kl)
        return feat, zhat

    def aux_loss(self, valid):
        """Reconstruction L1 plus the free-nats KL term over the valid bins."""
        rec, kl = self._aux
        m = valid.float()
        n = m.sum().clamp_min(1)
        return (rec * m).sum() / n + self.cfg["kl_beta"] * torch.clamp((kl * m).sum() / n, min=self.cfg["free_nats"])

    def probe_logits(self, feat):
        """(..., 17, 3) configuration logits of the probe from the latent state."""
        return self.probe(feat).view(*feat.shape[:-1], N_COMPONENTS, 3)


def parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
