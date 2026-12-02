"""Resource objectives must preserve distributions, energy, masks, and gradients."""
import unittest

import torch

from wind_objectives import resource_episode_loss, turbine_capacity_factor


class ResourceObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.curve = dict(name='linear', hub_height_m=3., cut_in_mps=0., cut_out_mps=10.,
                          speed=torch.tensor([0., 5., 10.]), capacity_factor=torch.tensor([0., .5, 1.]))
        self.settings = dict(wind_mean=0., wind_std=1., curves=[self.curve],
                             measurement_height_m=3., min_season_hours=2)

    def labels(self, speed):
        speed = torch.as_tensor(speed, dtype=torch.float32)
        return torch.stack((speed, torch.zeros_like(speed), torch.ones_like(speed)), dim=-1)

    def loss(self, predicted, observed, **kwargs):
        p, y = self.labels(predicted), self.labels(observed)
        return resource_episode_loss(p, y, torch.ones_like(y, dtype=torch.bool), **self.settings, **kwargs)

    def test_permutation_preserves_resource_score_but_not_hourly_error(self):
        result = self.loss([[4., 3., 2., 1.]], [[1., 2., 3., 4.]])
        self.assertAlmostEqual(result['resource_score'].item(), 0.)
        self.assertGreater(result['speed_mse'].item(), 0.)

    def test_matching_predictions_have_zero_objective(self):
        result = self.loss([[1., 2., 3., 4.]], [[1., 2., 3., 4.]])
        self.assertAlmostEqual(result['loss'].item(), 0.)

    def test_sites_and_seasons_cannot_cancel(self):
        # Pooled distributions match; each independent site is wrong.
        result = self.loss([[1., 2.], [3., 4.]], [[3., 4.], [1., 2.]])
        self.assertGreater(result['resource_score'].item(), 0.)
        predicted, observed = [[3., 4., 1., 2.]], [[1., 2., 3., 4.]]
        annual = self.loss(predicted, observed)
        seasonal = self.loss(predicted, observed, season_ids=torch.tensor([[0, 0, 1, 1]]))
        self.assertAlmostEqual(annual['resource_score'].item(), 0., delta=1e-6)
        self.assertGreater(seasonal['resource_score'].item(), 0.)

    def test_energy_alone_has_gradients_and_ignores_masked_labels(self):
        prediction = self.labels([[1., 2., 8.]]).requires_grad_()
        target = self.labels([[2., 3., float('nan')]])
        mask = torch.ones_like(target, dtype=torch.bool)
        mask[:, -1, :] = False
        result = resource_episode_loss(prediction, target, mask, **self.settings,
                                       speed_weight=0., direction_weight=0., distribution_weight=0.)
        self.assertTrue(torch.isfinite(result['loss']))
        result['loss'].backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(prediction.grad[0, :2, 0].abs().sum().item(), 0.)
        self.assertEqual(prediction.grad[0, -1].abs().sum().item(), 0.)

    def test_interpolation_limits_and_zero_energy_denominator(self):
        speed = torch.tensor([-1., 0., 2.5, 5., 9., 10., 11.])
        expected = torch.tensor([0., 0., .25, .5, .9, 0., 0.])
        torch.testing.assert_close(turbine_capacity_factor(speed, self.curve), expected)
        result = self.loss([[1., 1.]], [[0., 0.]])
        self.assertTrue(torch.isfinite(result['energy_loss']))


if __name__ == '__main__':
    unittest.main()
