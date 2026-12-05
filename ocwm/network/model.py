"""The observation network.

Tokens of the frozen encoders -> query pooling (left hand, right hand, context) -> per hand: pooled hand feature +
context + hand embedding, LayerNorm -> temporal encoder shared by the two hand streams (an encoding stage and
refinement stages; every refinement stage reads the softmax of the previous stage's label heads) -> heads:

* per-hand label heads at every stage (IMPACT: hand actions; IndustReal, CaptainCook4D: the configuration classifier,
  read from the first hand stream),
* on the final stage, per hand: phase logits and error-type logits; on the hidden state of both hands: the
  per-component head (J x 3 values) and, on IMPACT, the configuration classifier over C and the null class.

Rows of per-hand tensors are ordered (clip b, hand h) -> 2b + h.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..third_party.actfusion import MixedConvAttModule
from .config import ERROR_TYPES, PHASES, VALUES, NetworkConfig
from .pooling import HeldTokens, QueryPooling, autocast_on, sample_token_keep


@dataclass
class NetworkOutput:
    """Outputs of one forward pass over B clips of T frames.

    ``labels``: per stage, (2B, A, T) logits of the per-hand label heads (hand streams interleaved: 2b = left,
    2b + 1 = right); ``phase``: (2B, PHASES + ERROR_TYPES, T) phase logits followed by error-type logits;
    ``components``: (B, J * 3, T) per-component value logits; ``configuration``: (B, C, T) configuration-classifier
    logits or None; ``hands``: (B * T, 2, D) pooled hand-query features.
    """
    labels: list
    phase: Tensor
    components: Tensor
    configuration: Tensor | None
    hands: Tensor


class ObservationNetwork(nn.Module):
    """The observation network.

    Query pooling turns the frozen encoder tokens of a frame into two hand queries and one object query; the two hand
    streams pass through a temporal encoder and ``refinement_stages`` refinements with per-hand label heads; the final
    hidden states of both hands feed the phase and error-type head (per hand), the per-component head and, on IMPACT,
    the configuration classifier. Training-time regularisation: feature noise, input channel dropout, token dropping.
    """

    def __init__(self, config: NetworkConfig):
        super().__init__()
        c = self.config = config
        width = c.hidden_dim
        self.hand_embedding = nn.Parameter(torch.zeros(2, width))
        self.pooling = QueryPooling(c.sources, width, c.key_dim, c.held_chunk)
        self.input_norm = nn.LayerNorm(width)
        self.encoder = MixedConvAttModule(c.encoder_layers, width, c.kernel_size, c.dropout, pos="none")
        self.label_heads = nn.ModuleList([nn.Conv1d(2 * width, 2 * c.label_classes, 1, groups=2)
                                          for _ in range(1 + c.refinement_stages)])
        self.refinement_inputs = nn.ModuleList([nn.Conv1d(2 * c.label_classes, 2 * width, 1, groups=2)
                                                for _ in range(c.refinement_stages)])
        self.refinements = nn.ModuleList([MixedConvAttModule(c.refinement_layers, width, c.kernel_size, c.dropout, pos="none")
                                          for _ in range(c.refinement_stages)])
        self.phase_head = nn.Conv1d(2 * width, 2 * (PHASES + ERROR_TYPES), 1, groups=2)
        self.component_head = nn.Conv1d(2 * width, c.components * VALUES, 1)
        self.configuration_head = nn.Conv1d(2 * width, c.configuration_classes, 1) if c.configuration_classes else None

    # -- temporal encoder ------------------------------------------------------------------------------------------
    def _encode(self, module: MixedConvAttModule, x: Tensor) -> Tensor:
        for layer in module.layers:
            cache = layer.attn_indices      # window indices cached by the layer
            if cache is not None and (cache.device != x.device or (not torch.is_inference_mode_enabled() and cache.is_inference())):
                layer.attn_indices = None
            if self.training and self.config.activation_checkpointing:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

    @staticmethod
    def _grouped(module: nn.Conv1d, x: Tensor) -> Tensor:
        """Hand-specific 1x1 convolution: (2B, C, T) -> (B, 2C, T) -> groups of 2 -> (2B, C', T)."""
        pairs, channels, frames = x.shape
        return module(x.reshape(pairs // 2, 2 * channels, frames)).view(pairs, -1, frames)

    # -- regularisation (training only) --------------------------------------------------------------------------------
    def _regularisation(self, frames: Tensor, held: list):
        """Feature noise (0.1 x the clip's std, per source), input channel dropout (per clip and source) and token
        dropping over the tokens of all sources (per clip)."""
        c = self.config
        batch = frames.size(0)
        if not self.training:
            return frames, None, [{} for _ in held], 0
        if c.feature_noise > 0:
            scale = frames[:, ::16].float().std(dim=tuple(range(1, frames.ndim)), keepdim=True).to(frames.dtype)
            frames = frames + torch.randn_like(frames) * (c.feature_noise * scale)
        if c.input_dropout > 0:
            mask = (torch.rand((batch, 1, 1, frames.size(-1)), device=frames.device) >= c.input_dropout).to(frames.dtype)
            frames = frames * mask / (1 - c.input_dropout)
        keep = None
        if c.token_drop > 0:
            torch.rand(batch, c.sources[0].tokens, device=frames.device)    # unused draw; keeps the RNG stream of the reported runs
            keep = sample_token_keep(batch, c.tokens, c.token_drop, c.min_tokens_kept, frames.device)
        regs = []
        for h in held:
            reg, x = {}, h.samples
            if c.feature_noise > 0:
                with torch.no_grad():
                    s1, s2 = [], []
                    for j in range(0, x.size(0), 1024):
                        xc = x[j:j + 1024].double()
                        s1.append(xc.sum((1, 2)))
                        s2.append((xc * xc).sum((1, 2)))
                    s1 = torch.stack([t.sum() for t in torch.cat(s1).split(h.sizes)])
                    s2 = torch.stack([t.sum() for t in torch.cat(s2).split(h.sizes)])
                    n = torch.tensor(h.sizes, device=x.device, dtype=torch.float64) * x.size(1) * x.size(2)
                    mean = s1 / n
                    std = ((s2 / n - mean * mean).clamp(min=0) * n / (n - 1)).sqrt()
                    reg["scale"] = (c.feature_noise * std).float()[h.clip]
            if c.input_dropout > 0:
                m = (torch.rand(batch, x.size(2), device=x.device) >= c.input_dropout).float() / (1 - c.input_dropout)
                reg["mask"] = m[h.clip]
            regs.append(reg)
        seed = int(torch.randint(0, 2 ** 30, (1,)).item())
        return frames, keep, regs, seed

    # -- forward ---------------------------------------------------------------------------------------------------
    def forward(self, frames: Tensor, held: list) -> NetworkOutput:
        """frames (B, T, n_0, d_0) or (T, n_0, d_0): per-frame tokens of the first source; held: one ``HeldTokens``
        per further source (rows ordered clip-major)."""
        c = self.config
        if frames.ndim == 3:
            frames = frames[None]
        amp = autocast_on(frames.device)
        if not amp and frames.dtype != torch.float32:
            frames = frames.float()
        batch, length = frames.shape[:2]
        if length < 2:
            raise ValueError("temporal encoding requires at least two frames")
        if len(held) != len(c.sources) - 1 or any(h.row.numel() != batch * length or len(h.sizes) != batch for h in held):
            raise ValueError("held sources do not match the batch")
        held = [h if amp else HeldTokens(h.samples.float(), h.row, h.clip, h.sizes) for h in held]
        frames, keep, regs, seed = self._regularisation(frames, held)
        n0 = c.sources[0].tokens
        rows = frames.reshape(batch * length, n0, frames.size(-1))
        frame_keep = held_keep = None
        if keep is not None:
            frame_keep = keep[:, None, :n0].expand(batch, length, n0).reshape(-1, n0)
            off = self.pooling.offsets
            held_keep = [keep[:, off[i]:off[i + 1]][h.clip] for i, h in enumerate(held, start=1)]
        hands, context = self.pooling(rows, held, held_keep, frame_keep, regs, seed)
        z = hands
        hands = hands.view(batch, length, 2, c.hidden_dim)
        context = context.view(batch, length, c.hidden_dim)
        hidden = hands + context[:, :, None] + self.hand_embedding.to(hands.dtype)
        hidden = self.input_norm(hidden).permute(0, 2, 3, 1).reshape(2 * batch, c.hidden_dim, length).contiguous()
        hidden = self._encode(self.encoder, hidden)
        labels = [self._grouped(self.label_heads[0], hidden)]
        final = hidden
        for stage in range(c.refinement_stages):
            probabilities = labels[-1].float().softmax(dim=1)
            final = self._grouped(self.refinement_inputs[stage], probabilities.to(hidden.dtype))
            final = self._encode(self.refinements[stage], final)
            labels.append(self._grouped(self.label_heads[stage + 1], final))
        phase = self._grouped(self.phase_head, final)
        both = final.reshape(batch, 2 * c.hidden_dim, length)
        components = self.component_head(both)
        configuration = None if self.configuration_head is None else self.configuration_head(both)
        return NetworkOutput(labels, phase, components, configuration, z)


def parameter_counts(model: ObservationNetwork) -> dict:
    """Number of parameters in total and per top-level module."""
    out = {"total": sum(p.numel() for p in model.parameters())}
    for name, module in model.named_children():
        out[name] = sum(p.numel() for p in module.parameters())
    out["hand_embedding"] = model.hand_embedding.numel()
    return out
