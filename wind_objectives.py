"""Differentiable wind-distribution and aggregate turbine-energy objectives."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_resource_curves(folder, hub_heights, device='cpu', dtype=torch.float32):
    """Read the same local manufacturer tables used in notebook 3."""
    folder = Path(folder)
    specs = json.loads((folder/'curve_sources.json').read_text(encoding='utf-8'))
    curves = []
    for name, height in hub_heights.items():
        spec = specs[name]
        table = pd.read_csv(folder/spec['file'])
        speed = table['Wind Speed [m/s]'].to_numpy(float)
        power = table['Power [kW]'].to_numpy(float)
        if (len(speed) < 2 or not np.isfinite(speed).all() or not np.isfinite(power).all()
                or (np.diff(speed) <= 0).any() or (power < 0).any() or height <= 0
                or spec['rated_power_mw'] <= 0 or spec['cut_in_mps'] >= spec['cut_out_mps']):
            raise ValueError(f'Invalid resource curve: {name}')
        if speed[0] > spec['cut_in_mps'] or speed[-1] < spec['cut_out_mps']:
            raise ValueError(f'Resource training requires full operating-range coverage: {name}')
        curves.append(dict(name=name, hub_height_m=float(height),
                           cut_in_mps=float(spec['cut_in_mps']), cut_out_mps=float(spec['cut_out_mps']),
                           speed=torch.as_tensor(speed, device=device, dtype=dtype),
                           capacity_factor=torch.as_tensor(power/(1000*spec['rated_power_mw']),
                                                           device=device, dtype=dtype)))
    if not curves:
        raise ValueError('Resource training requires at least one turbine curve.')
    return curves


def turbine_capacity_factor(speed_mps, curve, measurement_height_m=3., shear_alpha=1/7):
    """Piecewise-linear power/rating; zero below cut-in and at/above cut-out.

    Segment selection is discrete, but interpolation carries speed gradients
    within each segment. No NumPy conversion or detachment occurs here.
    """
    if measurement_height_m <= 0:
        raise ValueError('Measurement height must be positive.')
    hub_speed = speed_mps*(curve['hub_height_m']/measurement_height_m)**shear_alpha
    knots, values = curve['speed'], curve['capacity_factor']
    i = torch.searchsorted(knots, hub_speed.contiguous(), right=True).clamp(1, len(knots)-1)
    power = values[i-1] + (hub_speed-knots[i-1])/(knots[i]-knots[i-1])*(values[i]-values[i-1])
    operating = (hub_speed >= curve['cut_in_mps']) & (hub_speed < curve['cut_out_mps'])
    return torch.where(operating, power, torch.zeros_like(power))


def resource_episode_loss(prediction, target, mask, *, wind_mean, wind_std, curves,
                          speed_weight=0.1, direction_weight=0.05,
                          distribution_weight=1., energy_weight=1.,
                          energy_cf_floor=0.005, measurement_height_m=3., shear_alpha=1/7,
                          season_ids=None, seasonal_weight=0.5, min_season_hours=32):
    """Compare each site's query distribution and average power on matched hours.

    W1 is normalized by the fixed development-training speed std. Energy is
    absolute mean-CF error divided by max(observed mean CF, energy_cf_floor),
    separately for each turbine, before averaging (errors cannot cancel).
    Whole-period and seasonal objectives are blended per episode. Query samples
    must remain uniform; sampled mean power represents energy per available hour,
    not an annualized production estimate. Selection excludes hourly/direction terms.
    """
    weights = [speed_weight, direction_weight, distribution_weight, energy_weight]
    if (not np.isfinite([*weights, wind_mean, wind_std, energy_cf_floor, measurement_height_m,
                         shear_alpha, seasonal_weight]).all() or min(weights) < 0
            or distribution_weight+energy_weight <= 0 or wind_std <= 0 or energy_cf_floor <= 0
            or measurement_height_m <= 0 or not 0 <= seasonal_weight <= 1
            or min_season_hours < 2 or not curves):
        raise ValueError('Invalid resource-objective settings.')
    if prediction.shape != target.shape or mask.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching [batch, query, 3] predictions, targets, and masks.')
    if prediction.shape[-1] != 3:
        raise ValueError('Resource objective requires speed, sine, and cosine outputs.')
    if season_ids is not None and season_ids.shape != prediction.shape[:2]:
        raise ValueError('Season IDs must match [batch, query].')

    def compare(observed, predicted):
        w1 = (torch.sort(predicted).values-torch.sort(observed).values).abs().mean()
        errors = []
        for curve in curves:
            observed_cf = turbine_capacity_factor(observed, curve, measurement_height_m, shear_alpha).mean()
            predicted_cf = turbine_capacity_factor(predicted, curve, measurement_height_m, shear_alpha).mean()
            errors.append((predicted_cf-observed_cf).abs()/observed_cf.clamp_min(energy_cf_floor))
        return dict(wasserstein_mps=w1, distribution_loss=w1/wind_std,
                    energy_loss=torch.stack(errors).mean())

    records, seasonal = [], {}
    for batch in range(len(prediction)):
        valid = mask[batch, :, 0]
        if not valid.any():
            raise ValueError('Each episode requires observed query speed.')
        observed_z, predicted_z = target[batch, valid, 0], prediction[batch, valid, 0]
        observed = (observed_z*wind_std+wind_mean).clamp_min(0.)
        predicted = (predicted_z*wind_std+wind_mean).clamp_min(0.)
        components = compare(observed, predicted)
        if season_ids is not None:
            episode_seasons = []
            seasons = season_ids[batch, valid]
            for season in torch.unique(seasons):
                selected = seasons == season
                if selected.sum() < min_season_hours:
                    continue
                metrics = compare(observed[selected], predicted[selected])
                seasonal.setdefault(int(season.item()), []).append(metrics)
                episode_seasons.append(metrics)
            if episode_seasons:
                components = {key: (1-seasonal_weight)*value + seasonal_weight*torch.stack(
                    [row[key] for row in episode_seasons]).mean() for key, value in components.items()}
        dm = mask[batch, :, 1:]
        direction_errors = prediction[batch, :, 1:][dm]-target[batch, :, 1:][dm]
        components['direction_mse'] = direction_errors.square().sum()/dm.sum().clamp_min(1)
        components['speed_mse'] = (predicted_z-observed_z).square().mean()
        records.append(components)
    result = {key: torch.stack([row[key] for row in records]).mean() for key in records[0]}
    result['resource_score'] = (distribution_weight*result['distribution_loss']
                                + energy_weight*result['energy_loss'])
    result['loss'] = (result['resource_score']+speed_weight*result['speed_mse']
                       + direction_weight*result['direction_mse'])
    result['seasonal'] = {season: {key: torch.stack([row[key] for row in rows]).mean()
                                  for key in rows[0]} for season, rows in seasonal.items()}
    return result
