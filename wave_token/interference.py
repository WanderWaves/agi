import torch


def interfere(wave_a, wave_b):
    """
    Combine two wave states.

    Complex amplitudes are added before calculating
    the resulting probability.
    """

    combined = wave_a.complex + wave_b.complex

    amplitude = torch.abs(combined)
    phase = torch.angle(combined)

    return amplitude, phase, torch.abs(combined) ** 2