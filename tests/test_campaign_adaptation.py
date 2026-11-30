"""Behavioral checks for campaign adaptation; no datasets or training run needed."""
import unittest

import torch

from wind_pipeline import WindContextModel


class CampaignAdaptationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.architecture = dict(n_features=4, n_targets=3, d_model=8, n_heads=2,
                                 d_ff=16, l_enc=1, l_dec=1, dropout=0.,
                                 activation='gelu', layer_norm_eps=1e-5)
        self.model = WindContextModel(**self.architecture, campaign_normalize_speed=True).eval()
        self.cx = torch.randn(2, 5, 4)
        self.cy = torch.randn(2, 5, 3)
        self.qx = torch.randn(2, 7, 4)
        self.cm = torch.ones_like(self.cx, dtype=torch.bool)
        self.ym = torch.ones_like(self.cy, dtype=torch.bool)
        self.qm = torch.ones_like(self.qx, dtype=torch.bool)

    def predict(self, labels, mask=None):
        return self.model(self.cx, self.cm, labels,
                          self.ym if mask is None else mask, self.qx, self.qm)

    def test_speed_tracks_campaign_shift_and_scale_per_episode(self):
        with torch.no_grad():
            original = self.predict(self.cy)
            scale = torch.tensor([2., 3.]).view(2, 1)
            shift = torch.tensor([-1., 4.]).view(2, 1)
            labels = self.cy.clone()
            labels[..., 0] = scale * labels[..., 0] + shift
            adapted = self.predict(labels)
        torch.testing.assert_close(adapted[..., 0], scale * original[..., 0] + shift)
        torch.testing.assert_close(adapted[..., 1:], original[..., 1:])

    def test_missing_speed_is_ignored_and_constant_campaign_has_finite_gradients(self):
        mask = self.ym.clone()
        mask[:, -1, 0] = False
        labels = self.cy.clone()
        labels[..., 0] = 2.
        masked_labels = labels.clone()
        masked_labels[:, -1, 0] = float('nan')
        expected = self.predict(labels, mask)
        actual = self.predict(masked_labels, mask)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()
                            if p.grad is not None))
        mask[..., 0] = False
        with self.assertRaisesRegex(ValueError, 'observed context speed'):
            self.predict(labels, mask)

    def test_chunks_and_checkpoint_architecture_preserve_predictions(self):
        restored = WindContextModel(**self.architecture, campaign_normalize_speed=True)
        restored.load_state_dict(self.model.state_dict())
        restored.eval()
        with torch.no_grad():
            expected = self.predict(self.cy)
            encoded = restored.encode_context(self.cx, self.cm, self.cy, self.ym)
            chunks = torch.cat([restored.predict_queries(encoded, self.qx[:, i:i+2], self.qm[:, i:i+2])
                                for i in range(0, self.qx.shape[1], 2)], dim=1)
        torch.testing.assert_close(chunks, expected)
        # Older checkpoint architectures omit the new arguments and keep the tensor API.
        legacy = WindContextModel(**self.architecture).eval()
        legacy.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            encoded = legacy.encode_context(self.cx, self.cm, self.cy, self.ym)
            self.assertIsInstance(encoded, torch.Tensor)
            torch.testing.assert_close(
                legacy(self.cx, self.cm, self.cy, self.ym, self.qx, self.qm),
                legacy.predict_queries(encoded, self.qx, self.qm))


if __name__ == '__main__':
    unittest.main()
