"""Sequential experimental design on a finite pool of feasible settings."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Campaigns:
    """Independent experiments with arrays indexed by campaign, then setting."""

    candidates: np.ndarray
    reference: np.ndarray
    test: np.ndarray
    response: np.ndarray
    target: np.ndarray
    errors: np.ndarray
    noise: float

    @property
    def budget(self):
        return self.errors.shape[1]


def campaigns(seed, count, dimensions, *, budget=50, pool=96, references=32,
              tests=128, active=None, noise=0.1, scale=0.3):
    """Simulate smooth responses. Only the first active controls matter.

    Draw each coordinate separately so adding irrelevant controls preserves
    the existing settings, response functions and noise for a given seed.
    """
    if active is None:
        active = dimensions
    if not 1 <= active <= dimensions or not 1 <= budget <= pool:
        raise ValueError("Check active dimensions, budget and pool size")
    if min(count, references, tests, noise, scale) <= 0:
        raise ValueError("Counts, noise and response scale must be positive")
    seeds = np.random.SeedSequence(seed).spawn(4)
    design, functions, errors, strata = map(np.random.default_rng, seeds)
    points = design.random((dimensions, count, pool + references + tests))
    # The first budget settings form a randomised Latin hypercube.
    for axis in points:
        ranks = strata.permuted(np.broadcast_to(np.arange(budget), (count, budget)), axis=1)
        axis[:, :budget] = (ranks + axis[:, :budget]) / budget
    points = points.transpose(1, 2, 0).copy()
    waves = 24
    phase = functions.uniform(0, 2*np.pi, (count, 1, waves))
    frequencies = functions.normal(size=(count, active, waves)) / scale
    angles = points[:, :, :active] @ frequencies + phase
    values = np.sqrt(2/waves) * np.cos(angles).sum(axis=-1)
    return Campaigns(points[:, :pool], points[:, pool:pool+references],
                     points[:, -tests:], values[:, :pool], values[:, -tests:],
                     errors.normal(scale=noise, size=(count, budget)), noise)


def kernel(distance_squared, length):
    return np.exp(-0.5 * distance_squared / length**2)


class Design:
    """Batched GP updates. The model never receives hidden response surfaces."""

    def __init__(self, candidates, reference, test, budget, noise, length=0.3):
        self.points = np.concatenate([candidates, reference, test], axis=1)
        self.batch, self.pool, self.dimensions = candidates.shape
        self.rows = np.arange(self.batch)
        self.ref = slice(self.pool, self.pool + reference.shape[1])
        self.test = slice(self.ref.stop, None)
        if not 1 <= budget <= self.pool or min(length, noise) <= 0:
            raise ValueError("Invalid budget, noise or length scale")
        self.budget, self.noise, self.length = budget, noise, length
        self.mean = np.zeros(self.points.shape[:2])
        self.variance = np.ones_like(self.mean)
        self.available = np.ones((self.batch, self.pool), dtype=bool)
        self.nearest = np.full(self.available.shape, np.inf)
        self.factors = np.empty((self.batch, budget, self.points.shape[1]))
        self.t = 0

        # Only the reference-to-candidate block is needed for variance reduction.
        self.cross = np.empty((self.batch, reference.shape[1], self.pool))
        for j in range(reference.shape[1]):
            d2 = np.sum((candidates - reference[:, j:j+1])**2, axis=-1)
            self.cross[:, j] = kernel(d2, length)

    def update(self, indices, readings):
        """Condition each model on one newly measured scalar response."""
        indices = np.asarray(indices)
        if indices.shape != (self.batch,) or np.shape(readings) != (self.batch,):
            raise ValueError("Supply one index and reading per campaign")
        if self.t >= self.budget or np.any((indices < 0) | (indices >= self.pool)):
            raise ValueError("Budget exhausted or invalid candidate index")
        selected = self.rows, indices
        if not self.available[selected].all():
            raise ValueError("Settings cannot be repeated")
        d2 = np.sum((self.points - self.points[selected][:, None])**2, axis=-1)
        self.nearest = np.minimum(self.nearest, np.sqrt(d2[:, :self.pool]))
        # Recover just the selected posterior covariance column from past updates.
        past = self.factors[:, :self.t]
        column = kernel(d2, self.length) - np.einsum(
            "bti,bt->bi", past, past[self.rows, :, indices])
        sd = np.sqrt(self.variance[selected] + self.noise**2)
        factor = column / sd[:, None]
        residual = (readings - self.mean[selected]) / sd
        self.mean += factor * residual[:, None]
        self.variance -= factor**2
        self.cross -= factor[:, self.ref, None] * factor[:, None, :self.pool]
        self.factors[:, self.t] = factor
        self.available[selected] = False
        self.t += 1

    def observe(self):
        """Candidate features depend only on settings and previous readings."""
        if self.t == 0:
            raise ValueError("Take the shared initial reading first")
        mean = self.mean[:, :self.pool]
        variance = self.variance[:, :self.pool]
        reduction = (self.cross**2).mean(axis=1) / (variance + self.noise**2)
        features = np.stack([mean, abs(mean), variance, reduction,
                             self.nearest / np.sqrt(self.dimensions),
                             np.full_like(mean, 1 - self.t / self.budget)], axis=-1)
        return features, self.available.copy()


class Experiment:
    """Simulation harness. Only this layer reads hidden targets and adds noise."""

    def __init__(self, data, *, controls=None, length=0.3):
        self.data = data
        columns = slice(None) if controls is None else list(controls)
        self.model = Design(data.candidates[:, :, columns], data.reference[:, :, columns],
                            data.test[:, :, columns], data.budget, data.noise, length)
        self.measure(np.zeros(self.model.batch, dtype=int))

    def measure(self, indices):
        observed = self.data.response[self.model.rows, indices]
        self.model.update(indices, observed + self.data.errors[:, self.model.t])

    def mse(self):
        return np.mean((self.model.mean[:, self.model.test] - self.data.target)**2, axis=1)
