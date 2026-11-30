"""Calibration moments, blocked data separation, and degenerate-input checks."""
import unittest

import numpy as np
import pandas as pd
import torch

from wind_pipeline import (apply_speed_calibration, calibrate_campaign_speed,
                           fit_speed_calibration, speed_distribution_metrics)


class SpeedCalibrationTests(unittest.TestCase):
    def test_affine_correction_matches_moments_when_clipping_is_inactive(self):
        predicted = np.arange(1., 9.)
        observed = 2*predicted+1
        fit = fit_speed_calibration(observed, predicted, min_hours=4)
        corrected = apply_speed_calibration(predicted, fit)
        np.testing.assert_allclose(corrected, observed)
        metrics = speed_distribution_metrics(observed, corrected)
        self.assertAlmostEqual(metrics['std_ratio'], 1.)
        self.assertAlmostEqual(metrics['p99_error_mps'], 0.)
        self.assertAlmostEqual(metrics['calm_fraction_error'], 0.)

    def test_scale_limit_nonnegative_output_and_constant_predictor(self):
        fit = fit_speed_calibration(np.arange(4.)*20, np.arange(4.), max_scale=2, min_hours=4)
        self.assertEqual(fit['scale'], 2.)
        self.assertGreaterEqual(apply_speed_calibration([-100.], fit)[0], 0.)
        fit = fit_speed_calibration(np.arange(4.), np.ones(4), min_hours=4)
        self.assertTrue(fit['constant_prediction'])
        self.assertEqual(fit['scale'], 1.)
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            fit_speed_calibration([1., np.nan], [1., 2.], min_hours=2)

    def test_campaign_check_labels_never_enter_context_or_correction_fit(self):
        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def encode_context(self, x, xm, y, ym):
                return x[0, :, 0].cpu().numpy()

            def predict_queries(self, encoded, x, xm):
                query_ids = x[0, :, 0].cpu().numpy()
                # Every calibration query must be absent from its context block.
                if np.intersect1d(encoded, query_ids).size:
                    raise AssertionError('Calibration query leaked into context')
                self.calls.append(query_ids.copy())
                return torch.cat((x[..., :1], torch.zeros((*x.shape[:2], 2))), dim=-1)

        model = RecordingModel().train()
        x = np.arange(1, 17, dtype=np.float32).reshape(-1, 1)
        y = np.column_stack((2*x[:, 0]+1, np.zeros((16, 2)))).astype(np.float32)
        normalization = {'wind_speed': pd.DataFrame({'mean': [0.], 'std': [1.]}, index=['speed_mps'])}
        args = dict(model=model, context_x=x, context_x_mask=np.ones_like(x, dtype=bool),
                    context_y_mask=np.ones_like(y, dtype=bool), normalization=normalization,
                    device=torch.device('cpu'), min_hours=2, n_blocks=4, query_chunk_size=3)
        original = calibrate_campaign_speed(context_y=y, **args)
        changed = y.copy()
        changed[12:, 0] += 100  # Change independent check truths only.
        modified = calibrate_campaign_speed(context_y=changed, **args)
        for method in ('raw', 'calibrated'):
            self.assertAlmostEqual(original['holdout_check'][method]['predicted_mean_mps'],
                                   modified['holdout_check'][method]['predicted_mean_mps'])
        self.assertTrue(model.training)  # Calibration restores model mode.
        self.assertEqual(original['fit_hours'], 16)
        self.assertAlmostEqual(original['scale'], 2.)
        self.assertAlmostEqual(original['offset_mps'], 1.)


if __name__ == '__main__':
    unittest.main()
