"""Numerical checks for the experimental design example (python -m unittest)."""

import unittest

import numpy as np

from sampling_env import Design, Experiment, RefittedDesign, campaigns, fit_lengths


class TestExperiment(unittest.TestCase):
    def test_training_refits_before_scoring(self):
        data = campaigns(31, 3, 4, budget=6, pool=9, references=4, tests=8)
        options = [0.12, 0.3, 0.9]
        training = Experiment(data, refit_options=options)
        evaluation = RefittedDesign(data.candidates, data.reference, data.test,
                                    data.budget, data.noise, 0.3, options)
        changed = False
        for step in range(data.budget):
            sites = np.full(len(data.response), step)
            if step:
                training.measure(sites)
            evaluation.update(sites, data.response[:, step] + data.errors[:, step])
            self.assertEqual(training.model.t, step + 1)
            np.testing.assert_array_equal(training.model.lengths, evaluation.lengths)
            np.testing.assert_allclose(training.model.observe()[0], evaluation.observe()[0])
            residual = evaluation.mean[:, evaluation.test] - data.target
            np.testing.assert_allclose(training.mse(), (residual**2).mean(axis=1))
            changed |= np.any(evaluation.lengths != 0.3)
        self.assertTrue(changed)

    def test_length_search(self):
        data = campaigns(31, 3, 1, budget=6, pool=6)
        readings = data.response + data.errors
        initial = np.full((3, 1), 0.3)
        options = [0.1, 0.5, 1.0]
        fitted = fit_lengths(data.candidates, readings, data.noise, initial, options)
        for i, (x, y) in enumerate(zip(data.candidates, readings)):
            def cost(length):
                gram = np.exp(-0.5 * ((x - x.T) / length)**2)
                gram += data.noise**2 * np.eye(len(y))
                return np.linalg.slogdet(gram)[1] + y @ np.linalg.solve(gram, y)

            self.assertEqual(fitted[i, 0], min([0.3, *options], key=cost))

    def test_refitted_posterior(self):
        data = campaigns(19, 2, 4, budget=8, pool=12, references=5, tests=7)
        design = RefittedDesign(data.candidates, data.reference, data.test,
                                data.budget, data.noise, 0.3, [0.1, 0.3, 0.7])
        indices = np.array([[0, 3, 5, 8, 6, 9, 2, 7], [0, 1, 3, 4, 5, 6, 7, 9]])
        readings = np.take_along_axis(data.response, indices, axis=1) + data.errors
        for step, sites in enumerate(indices.T):
            design.update(sites, readings[:, step])
            if step == 0:
                np.testing.assert_allclose(design.lengths, 0.3)
            for i, x in enumerate(design.points):
                used = indices[i, :step+1]
                dist = (x[:, None] - x) / design.lengths[i]
                prior = np.exp(-0.5 * np.sum(dist**2, axis=-1))
                gram = prior[np.ix_(used, used)] + data.noise**2 * np.eye(len(used))
                gain = np.linalg.solve(gram, prior[used]).T
                posterior = prior - gain @ prior[used]
                np.testing.assert_allclose(design.mean[i], gain @ readings[i, :step+1], atol=1e-11)
                np.testing.assert_allclose(design.variance[i], posterior.diagonal(), atol=1e-11)
                np.testing.assert_allclose(design.cross[i], posterior[design.ref, :design.pool],
                                           atol=1e-11)
                raw = np.linalg.norm(x[:design.pool, None] - x[used], axis=-1)
                np.testing.assert_allclose(design.nearest[i], raw.min(axis=1))
        with self.assertRaises(ValueError):
            design.reserve(indices[:, 0])

    def test_planning_without_responses(self):
        data = campaigns(21, 3, 4, budget=8)
        planner = Design(data.candidates, data.reference, data.test[:, :0],
                         data.budget, data.noise)
        measured = Design(data.candidates, data.reference, data.test,
                          data.budget, data.noise)
        for step in range(data.budget):
            indices = np.full(planner.batch, step)
            planner.reserve(indices)
            measured.update(indices, data.response[:, step] + data.errors[:, step])
            planned_features, planned_mask = planner.observe()
            measured_features, measured_mask = measured.observe()
            # Only the first two features (mean and magnitude) use the readings.
            np.testing.assert_allclose(planned_features[..., 2:], measured_features[..., 2:])
            np.testing.assert_array_equal(planned_mask, measured_mask)
            self.assertFalse(planner.mean.any())
            self.assertTrue(measured.mean.any())
            if step == 0:
                with self.assertRaisesRegex(ValueError, "fresh design"):
                    planner.update(indices + 1, data.response[:, 1])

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
