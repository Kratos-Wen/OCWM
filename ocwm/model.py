"""The configuration world model of one dataset and split: induced dynamics, change detector, observation potential
and exact decoding of a recording."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import detector as det
from .dynamics import Dynamics
from .inference import Decoding, TransitionChain, decode
from .potentials import observation_potential


@dataclass
class ConfigurationWorldModel:
    """The world model of one dataset and split.

    ``dynamics``: the induced dynamics; ``chains``: {procedure: TransitionChain}; ``categories``: {procedure:
    (states, J) value + 1 of every component in every admissible configuration}; ``classes``: {procedure: (states,)
    classifier class of every configuration}; ``w``: observation weight; ``detector_config`` and ``K``: change
    detector settings and its window in bins; ``tie_break``: rule for equal log evidence; ``detector``: the fitted
    change detector (after ``fit_detector``).
    """
    dynamics: Dynamics
    chains: dict
    categories: dict
    classes: dict
    w: float
    detector_config: det.DetectorConfig
    K: int
    bins_per_second: int
    tie_break: object = None
    detector: det.ChangeDetector | None = None

    @staticmethod
    def build(dataset, decoding_config) -> "ConfigurationWorldModel":
        """Induce the dynamics from the training tracks of ``dataset`` and set up the chains of every procedure."""
        dyn = Dynamics(dataset.spec, dataset.tracks)
        chains = {d: TransitionChain(L, dyn.rates["rates"]) for d, L in dyn.configurations.items()}
        X = {d: L["X"].astype(np.int64) for d, L in dyn.configurations.items()}
        categories = {d: dataset.spec.values(d, X[d]) + 1 for d in X}
        classes = {d: dataset.classes_of(d, X[d]) for d in X}
        cfg = decoding_config.detector
        return ConfigurationWorldModel(dyn, chains, categories, classes, decoding_config.observation_weight, cfg,
                                       cfg.window_bins(dataset.bins_per_second), dataset.bins_per_second, dataset.tie_break)

    def fit_detector(self, dataset, features_of):
        """Fit the change detector on the training recordings (hand features + changes of the training state tracks)."""
        rows = [(features_of(r), det.change_events(dataset.values[r], dataset.spec.bin_frames), dataset.participant(r))
                for r in dataset.train]
        self.detector = det.ChangeDetector(self.detector_config, self.bins_per_second).fit(rows)
        return self.detector

    def decode(self, class_prob: np.ndarray, detector_posterior: np.ndarray | None) -> Decoding:
        """class_prob: (n_bins, classes) bin-averaged classifier posteriors; detector_posterior: (n_bins, 4) or None."""
        def phi_of(d):
            """Log observation potential (n_bins, states) under procedure d."""
            return observation_potential(class_prob, self.classes[d], self.w)
        def factor_of(nb):
            """Change-detector transition factor for nb bins."""
            return det.transition_factor(detector_posterior, nb, self.detector_config, self.K, self.dynamics.edge_classes)
        use_detector = detector_posterior is not None and self.detector_config.kappa > 0
        return decode(self.chains, self.categories, phi_of, factor_of if use_detector else None, self.tie_break)
