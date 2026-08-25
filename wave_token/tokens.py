import math
import torch

from wave_state import WaveState


class Token:
    def __init__(
        self,
        name,
        amplitude=1.0,
        phase=0.0,
        components=None
    ):
        self.name = name
        self.wave = WaveState(amplitude, phase)

        if components is None:
            self.components = [name]
        else:
            self.components = components

    def __repr__(self):
        return (
            f"Token("
            f"name={self.name}, "
            f"{self.wave}, "
            f"components={self.components}"
            f")"
        )


def interaction_strength(token_a, token_b):
    """
    Toy interaction model.

    Measures how aligned the phases are.

    +1  = strongly constructive
     0  = neutral
    -1  = strongly destructive
    """

    phase_difference = (
        token_a.wave.phase -
        token_b.wave.phase
    )

    return torch.cos(phase_difference)


def compose(token_a, token_b):
    """
    Combine two tokens using complex wave interaction.
    """

    a = token_a.wave.complex
    b = token_b.wave.complex

    combined = a + b

    amplitude = torch.abs(combined)
    phase = torch.angle(combined)

    strength = interaction_strength(
        token_a,
        token_b
    )

    name = f"{token_a.name}_{token_b.name}"

    components = (
        token_a.components +
        token_b.components
    )

    result = Token(
        name=name,
        amplitude=amplitude.item(),
        phase=phase.item(),
        components=components,
    )

    return result, strength.item()