"""Dataset adapter for preprocessed Map-free Relocalization."""

from dust3r.datasets.base.posed_pairs import PosedPairs


class MapFree(PosedPairs):
    """Training overlap pairs or validation reference/query pairs."""
