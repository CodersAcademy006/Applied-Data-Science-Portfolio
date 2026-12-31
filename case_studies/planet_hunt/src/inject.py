"""Plant a fake planet in a real star's raw brightness, so we know exactly what the search should find."""
import numpy as np
from data import CADENCE

R_SUN_IN_EARTH = 109.1
G_UNITS = 4.2095  # (a / R_sun)^3 = G_UNITS^3 * M * (P in days)^2


def a_over_rstar(period, mass, radius):
    return G_UNITS * mass ** (1 / 3) * period ** (2 / 3) / radius


def model(t, period, t0, rp_earth, b, mass, radius, u1=0.4, u2=0.25):
    """Fractional dip of a dark disc crossing a limb-darkened star on a circular orbit.

    Uses the small-planet shortcut: covered area times the brightness of the star under the planet.
    Each long-cadence point is the average of 7 instants, because the telescope collected light for 29 minutes."""
    k = rp_earth / R_SUN_IN_EARTH / radius
    a = a_over_rstar(period, mass, radius)
    out = np.zeros(len(t))
    near = np.abs((t - t0 + period / 2) % period - period / 2) < period * (1 + k) / (np.pi * a) + CADENCE
    if not near.any():
        return out
    ts = t[near][:, None] + (np.arange(7) - 3)[None, :] * CADENCE / 7
    ang = 2 * np.pi * (ts - t0) / period
    z = a * np.hypot(np.sin(ang), (b / a) * np.cos(ang))
    z = np.where(np.cos(ang) > 0, z, 10.0)
    d = np.maximum(z, 1e-6)
    c1 = np.clip((d**2 + k**2 - 1) / (2 * d * k), -1, 1)
    c2 = np.clip((d**2 + 1 - k**2) / (2 * d), -1, 1)
    lens = k**2 * np.arccos(c1) + np.arccos(c2) - 0.5 * np.sqrt(np.clip((-d + k + 1) * (d + k - 1) * (d - k + 1) * (d + k + 1), 0, None))
    area = np.where(z >= 1 + k, 0.0, np.where(z <= 1 - k, np.pi * k**2, lens))
    mu = np.sqrt(np.clip(1 - np.minimum(z, 1 - k / 2) ** 2, 0, 1))
    light = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
    out[near] = -(area / np.pi * light).mean(axis=1)
    return out
