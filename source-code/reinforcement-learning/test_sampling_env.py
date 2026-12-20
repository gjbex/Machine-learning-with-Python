"""Numerical checks for the experimental design example (python -m unittest)."""

import unittest

import numpy as np

from sampling_env import Experiment, campaigns


class TestExperiment(unittest.TestCase):
    def test_posterior(self):
        for d in (1, 4, 10):
            data = campaigns(31, 2, d, budget=5, pool=9, references=4, tests=8)
            experiment = Experiment(data)
            model = experiment.model
            selections = np.array([[0, 3, 5, 6, 8], [0, 1, 2, 3, 4]])
            for indices in selections.T[1:]:
                experiment.measure(indices)
            for i, sites in enumerate(selections):
                x = model.points[i]
                d2 = np.sum((x[:, None] - x)**2, axis=-1)
                prior = np.exp(-d2 / (2 * model.length**2))
                gram = prior[np.ix_(sites, sites)] + data.noise**2 * np.eye(len(sites))
                gain = np.linalg.solve(gram, prior[sites]).T
                posterior = prior - gain @ prior[sites]
                observed = data.response[i, sites] + data.errors[i]
                np.testing.assert_allclose(model.mean[i], gain @ observed, atol=1e-11)
                np.testing.assert_allclose(model.variance[i], posterior.diagonal(), atol=1e-11)
                np.testing.assert_allclose(model.cross[i], posterior[model.ref, :9], atol=1e-11)

    def test_hidden_data(self):
        data = campaigns(11, 3, 6)
        original = Experiment(data).model.observe()[0]
        data.target[:] = 99
        data.response[:, 1:] = 99
        data.test[:] = 0
        np.testing.assert_array_equal(original, Experiment(data).model.observe()[0])

    def test_extra_controls(self):
        small = campaigns(7, 4, 2)
        large = campaigns(7, 4, 10, active=2)
        np.testing.assert_allclose(small.response, large.response)
        np.testing.assert_allclose(small.target, large.target)
        experiment = Experiment(large, controls=[0, 1])
        np.testing.assert_allclose(experiment.mse(), Experiment(small).mse())
        with self.assertRaises(ValueError):
            experiment.measure(np.zeros(4, dtype=int))
