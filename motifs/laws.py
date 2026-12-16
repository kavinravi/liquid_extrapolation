"""Matched training orders and the two chains witnessing the information lower bounds."""

import numpy as np

COMMANDS = "ABC"
ORDERS = {"two": "ABACBCBAC", "three": "ABACBACBC", "four": "ABCBACBAC"}
PROBES = ("CAB", "CABA")


def letters(word):
    return np.array([COMMANDS.index(a) for a in word])


def chain(pattern, damped, rates):
    """One column rotation per edge. A possible last damping acts only on coordinate d."""
    actions = letters(pattern)[::-1]
    d = len(actions) + 1 - damped
    if d < 2 or len(rates) != len(actions) or np.any(actions[1:] == actions[:-1]):
        raise ValueError("Expected one rate per letter in a reduced chain")
    gen = np.zeros((len(COMMANDS), d, d))
    for j, a in enumerate(actions):
        if j == d - 1:
            if rates[j] < 0:
                raise ValueError("Negative damping")
            gen[a, j, j] = -rates[j]
        else:
            gen[a, j + 1, j] = rates[j]
            gen[a, j, j + 1] = -rates[j]
    return gen


def transitions(gen, commands, times):
    """Exponentiate the disjoint rotation planes and last scalar exactly."""
    d = gen.shape[-1]
    angles = times[..., None] * gen[commands].diagonal(-1, -2, -1)
    out = np.zeros((*angles.shape[:-1], d, d))
    j = np.arange(d - 1)
    out[..., j + 1, j] = np.sin(angles)
    out[..., j, j + 1] = -out[..., j + 1, j]
    cos = np.cos(angles)
    out[..., 0, 0] = cos[..., 0]
    out[..., j[1:], j[1:]] = cos[..., :-1] * cos[..., 1:]
    out[..., -1, -1] = cos[..., -1] * np.exp(times * gen[commands, -1, -1])
    return out
