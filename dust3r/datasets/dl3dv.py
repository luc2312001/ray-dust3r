"""Dataset adapter for preprocessed DL3DV-10K."""

from dust3r.datasets.base.posed_pairs import PosedPairs


class DL3DV(PosedPairs):
    """Two views sampled at the preprocessing stride within one capture."""
