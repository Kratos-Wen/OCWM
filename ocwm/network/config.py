"""Configuration of the observation network (``configs/model/<dataset>_<split>.json``, section ``network``)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

PHASES = 3          # per hand: normal / mistake / correction
ERROR_TYPES = 6     # per hand: multi-label error types
VALUES = 3          # component values -1 / 0 / 1 as classes value + 1


@dataclass(frozen=True)
class Source:
    """A token source. The first source is read for every frame (V-JEPA 2.1); the others are sampled sparsely and
    held causally (DINOv3)."""
    name: str
    tokens: int
    dim: int
    layernorm: bool


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture and regularisation of the observation network.

    ``label_classes``: size of the per-hand label head (IMPACT: hand actions; IndustReal and CaptainCook4D: the
    configuration / step classifier); ``components``: J of the per-component head; ``configuration_classes``: size of
    the IMPACT configuration classifier including the null class (0: no such head); ``sources``: the token sources;
    ``held_chunk``: held samples evaluated in chunks of this size; the remaining fields are the widths, depths and
    regularisation strengths of the network.
    """
    label_classes: int                      # per-hand label head (IMPACT: actions; IndustReal, CaptainCook4D: classifier)
    components: int                         # J of the per-component head
    configuration_classes: int = 0          # IMPACT configuration classifier over C and the null class (0: none)
    sources: tuple = field(default_factory=lambda: (Source("vjepa2_1", 16, 1664, False), Source("dinov3", 144, 1024, True)))
    hidden_dim: int = 256
    key_dim: int = 128
    encoder_layers: int = 10
    refinement_stages: int = 2
    refinement_layers: int = 8
    kernel_size: int = 5
    dropout: float = 0.3
    input_dropout: float = 0.3
    token_drop: float = 0.25
    min_tokens_kept: int = 4
    feature_noise: float = 0.1
    label_smoothing: float = 0.1
    smoothing_weight: float = 0.15
    smoothing_clip: float = 16.0
    component_loss_weight: float = 1.0
    configuration_loss_weight: float = 0.0625
    held_chunk: int = 1024                  # held samples evaluated (and perturbed) in chunks of this size
    activation_checkpointing: bool = True

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(s if isinstance(s, Source) else Source(**s) for s in self.sources))
        if len(self.sources) < 1 or min(self.label_classes, self.components, self.hidden_dim, self.key_dim) < 1:
            raise ValueError("invalid network geometry")
        if self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("temporal kernel must be odd and at least three")
        if not 1 <= self.min_tokens_kept <= sum(s.tokens for s in self.sources):
            raise ValueError("min_tokens_kept must be in [1, number of tokens]")

    @property
    def tokens(self) -> int:
        """Tokens per frame over all sources."""
        return sum(s.tokens for s in self.sources)

    def to_dict(self) -> dict:
        """JSON-serialisable form (sources as dicts)."""
        d = asdict(self)
        d["sources"] = [asdict(s) for s in self.sources]
        return d

    @staticmethod
    def from_dict(d: dict) -> "NetworkConfig":
        """Inverse of ``to_dict``."""
        return NetworkConfig(**d)
