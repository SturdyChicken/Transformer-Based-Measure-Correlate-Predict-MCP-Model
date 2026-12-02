"""Offline regression checks: python -m unittest discover -s tests -v."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

import wind_pipeline as w


def row(year=2005, doy=1, hour=1, speed=2, vector=1, direction=90):
    return ','.join(map(str, [year, doy, hour, 0, 0, 0, 0, 0, 0, 0, speed, vector, direction, 0, 0, 0, 0, 0]))


class WindPipelineTests(unittest.TestCase):
    def test_discovery_follows_hourly_anchor_not_filename(self):
        html = '<table><tr><td>2005<td><a href="d.txt">Daily</a><td><a href="odd-name.csv?x=1">Hourly</a><a href="n.txt">Notes</a></tr></table>'
        links = w.discover_hourly_links(html, 'https://example.org/station/archive.htm')
        self.assertEqual(links.iloc[0].url, 'https://example.org/station/odd-name.csv?x=1')
        repeated = w.discover_hourly_links(html.replace('</table>', html + '</table>'), 'https://example.org/station/archive.htm')
        self.assertEqual(len(repeated), 1)

    def test_azmet_cache_adds_new_station_and_rebases_legacy_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def station(site):
                original = root / 'azmet' / site / '2005.txt'
                original.parent.mkdir(parents=True)
                content = row().encode('ascii')
                original.write_bytes(content)
                url = f'https://example.org/{site}/2005.txt'
                original.with_suffix('.txt.provenance.json').write_text(json.dumps(
                    dict(url=url, sha256=hashlib.sha256(content).hexdigest())), encoding='utf-8')
                return dict(site_id=site, year=2005, url=url, notes_url=None, path=str(original))

            legacy = dict(station('az06'), path='old-root/azmet/az06/2005.txt')
            added = station('az07')
            pd.DataFrame([legacy]).to_csv(root / 'azmet_manifest.csv', index=False)
            (root / 'station_notes.json').write_text('[]', encoding='utf-8')
            w.save_json(root / 'source_issues.json', [{'site_id': 'az06', 'kind': 'metadata_http'}])
            issues = pd.DataFrame([{'site_id': 'az07', 'year': 2005, 'kind': 'notes_http'}])
            with patch.object(w, 'acquire_azmet', return_value=(pd.DataFrame([added]), pd.DataFrame(), issues)) as fetch:
                manifest, _, _ = w.cached_azmet(root, sites=('az06', 'az07'))
                fetch.assert_called_once_with(root, ['az07'], write_index=False)
            self.assertEqual(manifest.site_id.tolist(), ['az06', 'az07'])
            self.assertEqual(manifest.path.tolist(), [
                str(root / 'azmet/az06/2005.txt'), added['path']])
            cached, _, cached_issues = w.cached_azmet(root, download=False, sites=('az06',))
            self.assertEqual(cached.site_id.tolist(), ['az06'])
            self.assertEqual(cached_issues.kind.tolist(), ['metadata_http'])
            self.assertEqual(pd.read_csv(root / 'azmet_manifest.csv').site_id.tolist(), ['az06', 'az07'])

    def test_hour24_leap_year_missing_and_calm(self):
        records = [row(2008, 366, 24), row(2005, 366, 1), row(hour=0),
                   row(hour=2, speed=999, direction=9999), row(hour=3, speed=-1),
                   row(hour=4, direction=361), row(hour=5, speed=0, vector=0),
                   row(hour=6, direction=360)]
        d = w.read_azmet(io.StringIO('\n'.join(records)), 'az06')
        self.assertEqual(d.time_utc.iloc[0], pd.Timestamp('2009-01-01T07:00Z'))
        self.assertEqual(d.interval_start_utc.iloc[0], pd.Timestamp('2009-01-01T06:00Z'))
        self.assertTrue(d.invalid_timestamp.iloc[1:3].all())
        self.assertTrue(d.documented_missing.iloc[3])
        self.assertFalse(d.speed_valid.iloc[4])
        self.assertFalse(d.direction_valid.iloc[5])
        self.assertFalse(d.direction_valid.iloc[6])
        self.assertEqual(d.direction_deg.iloc[7], 0)
        self.assertTrue(d.estimated_observation.isna().all())

    def test_duplicate_quarantine_and_coverage_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'hourly.txt'
            path.write_text('\n'.join([row(hour=1), row(hour=1), row(hour=24)]))
            manifest = pd.DataFrame([{'site_id': 'az06', 'path': path}])
            metadata = pd.DataFrame([{'site_id': 'az06', 'measurement_height_m': np.nan}])
            wind, audit, gaps = w.clean_azmet(manifest, metadata, '2005-01-01', '2005-01-01')
            self.assertEqual(audit.duplicate.sum(), 2)
            self.assertEqual(len(wind), 1)
            self.assertEqual(len(gaps), 23)
            station, yearly, monthly = w.coverage_report(wind, ['az06', 'az05'], '2005-01-01', '2005-01-01')
            self.assertEqual(monthly.expected.sum(), 48)
            self.assertEqual(monthly.speed_valid.sum(), 1)
            self.assertEqual(station.loc[station.site_id.eq('az05'), 'speed_coverage'].item(), 0)
            self.assertEqual(yearly.year.unique().tolist(), [2005])


    def test_netcdf_and_zip_preserve_grid_and_component_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'winds.nc'
            ds = xr.Dataset({name: (('valid_time', 'latitude', 'longitude'), np.ones((2, 1, 1)), {'units': 'm s**-1'})
                             for name in ['u10', 'v10', 'u100', 'v100']},
                            coords={'valid_time': pd.date_range('2005-01-01', periods=2, freq='h'),
                                    'latitude': [33.0], 'longitude': [248.0]})
            ds.to_netcdf(path, engine='netcdf4')
            direct, inspection = w.load_era5(path, 'az06')
            self.assertEqual(direct.era5_grid_longitude.unique().tolist(), [248.0])
            self.assertTrue(set(w.ERA_COLUMNS).issubset(direct))
            zipped = Path(directory) / 'response.download'
            with zipfile.ZipFile(zipped, 'w') as archive:
                archive.write(path, '../../wind.nc')
            from_zip, _ = w.load_era5(zipped, 'az06')
            pd.testing.assert_frame_equal(direct, from_zip)
            ds['u10'].attrs['units'] = 'knots'
            ds.to_netcdf(path, engine='netcdf4')
            with self.assertRaises(ValueError):
                w.load_era5(path, 'az06')


    def test_era5_request_includes_following_utc_day(self):
        request = w.era5_request(33, -112)
        self.assertEqual(request['date'], ['2005-01-01/2020-01-01'])
        self.assertEqual(request['variable'], w.ERA_VARIABLES)

    def test_extra_field_missing_row_is_flagged_and_retained(self):
        text = row(hour=1) + '\n' + row(hour=2, speed=999, vector=999, direction=999) + ',999'
        audit = w.read_azmet(io.StringIO(text), 'az06')
        self.assertEqual(len(audit), 2)
        self.assertTrue(audit.schema_anomaly.iloc[1])
        self.assertTrue(pd.notna(audit.time_utc.iloc[1]))
        self.assertFalse(audit.speed_valid.iloc[1])

    def test_documented_surrogate_wind_is_not_a_target_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'hourly.txt'
            path.write_text(row(2009, 277, 1))  # October 4
            notes = pd.DataFrame([dict(site_id='az15', year=2009, source='https://azmet.arizona.edu/azmet/data/1509note.txt',
                text='Mast failure October 4, 2009; replaced from Phoenix Greenway.', mentions_change=True, mentions_estimates=False)])
            manifest = pd.DataFrame([dict(site_id='az15', path=path)])
            metadata = pd.DataFrame([dict(site_id='az15', measurement_height_m=np.nan)])
            wind, audit, gaps = w.clean_azmet(manifest, metadata, '2009-10-04', '2009-10-04', notes)
            self.assertTrue(audit.estimated_observation.iloc[0])
            self.assertTrue(audit.substituted_from_other_site.iloc[0])
            self.assertFalse(wind.speed_valid.iloc[0])
            self.assertTrue(pd.isna(wind.speed_mps.iloc[0]))


    def test_unknown_sensor_change_quarantines_only_az22_local_2006(self):
        records = [row(2005, 365, 24), row(2006, 1, 1), row(2006, 365, 24), row(2007, 1, 1)]
        notes = pd.DataFrame([dict(site_id='az22', year=2006, source='local annual note',
            text='Replaced all equipment after power faults; replacement date unknown.',
            mentions_change=True, mentions_estimates=False)])
        metadata = pd.DataFrame(dict(site_id=['az22', 'az06'], measurement_height_m=[3., 3.]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'hourly.txt'
            path.write_text('\n'.join(records))
            manifest = pd.DataFrame([dict(site_id=site, path=path) for site in metadata.site_id])
            wind, audit, _ = w.clean_azmet(manifest, metadata, '2005-12-31', '2007-01-01', notes)
        affected = audit.site_id.eq('az22') & audit.year.eq(2006)
        self.assertEqual(int(affected.sum()), 2)
        self.assertTrue(audit.loc[affected, 'documented_station_event'].all())
        self.assertFalse(audit.loc[affected, ['speed_valid', 'direction_valid', 'vector_speed_valid']].any().any())
        self.assertTrue(audit.loc[affected, ['speed_mps', 'direction_deg', 'vector_speed_mps']].isna().all().all())
        self.assertTrue(audit.loc[~affected, ['speed_valid', 'direction_valid', 'vector_speed_valid']].all().all())
        # Hour 24 of Dec 31, 2006 ends in UTC on Jan 1, 2007, and is still excluded.
        boundary = wind.site_id.eq('az22') & wind.time_utc.eq(pd.Timestamp('2007-01-01T07:00Z'))
        self.assertTrue(wind.loc[boundary, 'speed_mps'].isna().all())
        self.assertEqual(int(boundary.sum()), 1)


    def test_rotating_multi_reference_training_episodes(self):
        times = w.expected_hours('2004-01-01', '2006-12-31')
        sites = list(w.SITES)
        calm = np.arange(len(times)) % 2 == 0
        wind = pd.concat([pd.DataFrame(dict(site_id=site, time_utc=times,
            speed_mps=np.where(calm, 0., float(i + 2)), direction_deg=90.,
            speed_valid=True, direction_valid=~calm)) for i, site in enumerate(sites)], ignore_index=True)
        cutoff = pd.Timestamp('2006-01-01T07:00Z')
        # Neither extreme held-out labels nor post-cutoff development data may fit the scaler.
        wind.loc[wind.site_id.isin(['az19', 'az15']) | wind.time_utc.gt(cutoff), 'speed_mps'] = 1e6
        era = pd.concat([pd.DataFrame({'site_id': site, 'time_utc': times,
                    **{c: float(i + 1) for c in w.ERA_COLUMNS}}) for i, site in enumerate(sites)], ignore_index=True)
        era.loc[era.time_utc.eq(times[0]), 'u10_mps'] = np.nan
        meta = pd.DataFrame(dict(site_id=sites, latitude_deg=33., longitude_deg=-112.,
                                 ground_elevation_m=np.nan, measurement_height_m=3.))
        meta.loc[meta.site_id.isin(['az19', 'az15']), 'measurement_height_m'] = 999.
        meta.loc[meta.site_id.eq('az05'), 'latitude_deg'] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            wind.to_parquet(folder / 'wind.parquet', index=False)
            era.to_parquet(folder / 'era5.parquet', index=False)
            meta.to_json(folder / 'metadata.json', orient='records')
            data = w.prepare_training_data(folder / 'wind.parquet', folder / 'era5.parquet',
                folder / 'metadata.json', start='2004-01-01', end='2006-12-31',
                fit_end_local='2005-12-31', campaign_months=(3, 6, 12))
            self.assertEqual(set(data['sites']), set(sites[:4]))
            self.assertEqual(data['n_references'], 2)
            self.assertEqual(data['excluded_unobserved_metadata'], ['ground_elevation_m'])
            self.assertFalse(any('height' in name for name in data['feature_names']))
            self.assertAlmostEqual(data['normalization']['wind_speed'].loc['speed_mps', 'mean'], 1.75)
            self.assertEqual(data['times_utc'][-1], cutoff.tz_localize(None).to_datetime64())
            self.assertNotIn('target_speed_mps', data['feature_names'])
            self.assertEqual(len(data['feature_names']), len(set(data['feature_names'])))
            first = w.sample_training_episode(data, np.random.default_rng(27))
            repeat = w.sample_training_episode(data, np.random.default_rng(27))
            for name in ('context_x', 'context_y', 'query_x', 'query_y', 'context_times_utc', 'query_times_utc'):
                np.testing.assert_array_equal(first[name], repeat[name])
            rng, targets = np.random.default_rng(41), set()
            lengths = set()
            for _ in range(20):
                ep = w.sample_training_episode(data, rng)
                targets.add(ep['target_site_id'])
                lengths.add(ep['campaign_months'])
                self.assertEqual(len(set([ep['target_site_id'], *ep['reference_site_ids']])), 3)
                self.assertTrue(set([ep['target_site_id'], *ep['reference_site_ids']]).issubset(data['development_sites']))
                begin = ep['campaign_start_utc'].tz_localize(None).to_datetime64()
                finish = ep['campaign_end_utc'].tz_localize(None).to_datetime64()
                self.assertEqual(ep['campaign_start_utc'] + pd.DateOffset(months=ep['campaign_months']), ep['campaign_end_utc'])
                self.assertLessEqual(ep['campaign_end_utc'], data['fit_end_utc'])
                self.assertGreaterEqual(ep['usable_context_hours'], 24)
                self.assertEqual(np.intersect1d(ep['context_times_utc'], ep['query_times_utc']).size, 0)
                for role in ('context', 'query'):
                    t = ep[role + '_times_utc']
                    inside = (t > begin) & (t <= finish)
                    self.assertTrue(inside.all() if role == 'context' else not inside.any())
                    self.assertEqual(len(t), len(np.unique(t)))
                    ids = np.searchsorted(data['times_utc'], t)
                    for kind in ('x', 'y'):
                        a, mask = ep[role + '_' + kind], ep[role + '_' + kind + '_mask']
                        self.assertEqual(a.dtype, np.float32)
                        self.assertEqual(a.shape, mask.shape)
                        self.assertTrue(np.isfinite(a).all())
                        self.assertTrue((a[~mask] == 0).all())
                    self.assertTrue(ep[role + '_y_mask'][:, 0].all())
                    self.assertTrue((~ep[role + '_y_mask'][:, 1]).any())
                    np.testing.assert_array_equal(ep[role + '_y'], data['sites'][ep['target_site_id']]['wind'][ids])
                    for slot, reference in enumerate(ep['reference_site_ids'], start=1):
                        j = data['feature_names'].index(f'reference_{slot}_speed_mps')
                        np.testing.assert_array_equal(ep[role + '_x'][:, j], data['sites'][reference]['wind'][ids, 0])
            self.assertEqual(targets, set(data['development_sites']))
            self.assertEqual(lengths, {3, 6, 12})
            # Context minimum applies before subsampling, so returning two rows is allowed.
            self.assertEqual(w.sample_training_episode(data, rng, n_context=2)['context_x'].shape[0], 2)
            with self.assertRaisesRegex(ValueError, 'after 2 attempts'):
                w.sample_training_episode(data, rng, min_context_hours=100000, max_attempts=2)
            with self.assertRaises(TypeError):
                w.sample_training_episode(data, 42)
            with self.assertRaisesRegex(ValueError, 'N_REFERENCES'):
                w.prepare_training_data(n_references=4)


if __name__ == '__main__':
    unittest.main()
