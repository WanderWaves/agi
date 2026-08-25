import torch


class WaveState:
    """
    Tiny classical wave-like representation.

    Each state has:
        amplitude : how strongly the state is present
        phase     : its phase
        complex   : amplitude * exp(i * phase)
    """

    def __init__(self, amplitude=1.0, phase=0.0):
        self.amplitude = torch.tensor(float(amplitude))
        self.phase = torch.tensor(float(phase))

    @property
    def complex(self):
        return self.amplitude * torch.exp(
            1j * self.phase
        )

    def probability(self):
        return torch.abs(self.complex) ** 2

    def __repr__(self):
        return (
            f"WaveState("
            f"amplitude={self.amplitude.item():.3f}, "
            f"phase={self.phase.item():.3f}, "
            f"probability={self.probability().item():.3f}"
            f")"
        )