"""Exercise the thermal yield scheduler with small synthetic catalogues."""
import unittest

import pandas as pd

import lifesim


class TestMilestones(unittest.TestCase):
    def run_survey(self, stars, characterization=False, sample_size=1):
        bus = lifesim.Bus()
        optimizer = lifesim.Optimizer(name='opt')
        bus.add_module(optimizer)
        bus.add_module(lifesim.AhgsModule(name='ahgs'))
        bus.connect(('opt', 'ahgs'))
        bus.data.options.set_scenario('baseline')
        bus.data.options.array['t_slew'] = 0.
        bus.data.options.optimization.update(
            limit_mode='experiments', opt_limit='experiments', opt_limit_factor=0.9,
            characterization=characterization,
            experiments={
                name: dict(temp_s_min=temp, temp_s_max=temp, radius_p_min=0.5,
                           radius_p_max=1.5, in_HZ=True, sample_size=sample_size)
                for name, temp in [('A', 5000), ('B', 3500)]
            },
        )
        bus.data.catalog = pd.DataFrame([
            dict(nstar=star, nuniverse=u, temp_s=temp, radius_p=1., habitable=True,
                 snr_1h=snr, maxsep_snr_1h=snr)
            for star, (temp, snr, universes) in enumerate(stars)
            for u in universes
        ])
        optimizer.ahgs()
        self.assertEqual(bus.data.optm['hit_limit'], {'A': True, 'B': True})
        return bus.data.catalog.loc[bus.data.catalog.detected]

    def test_single_completion_reprioritizes_before_next_observation(self):
        for characterization in (False, True):
            with self.subTest(characterization=characterization):
                detected = self.run_survey([
                    (5000, 30., range(9)),     # A succeeds in universes 0-8.
                    (5000, 20., range(10)),    # Cheaper than B, but A is done.
                    (3500, 10., range(1, 10)), # B succeeds in universes 1-9.
                ], characterization)
                self.assertEqual(set(detected.nstar), {0, 2})
                # Both individually reach 90%, with only 80% joint success.
                self.assertEqual(detected.groupby('nuniverse').size().eq(2).sum(), 8)

    def test_below_threshold_requires_another_observation(self):
        detected = self.run_survey([
            (5000, 40., range(10)),
            (5000, 30., range(8)),  # Only 8/10 have two planets so far.
            (5000, 20., [8]),       # Exactly 9/10 now have two planets.
            (3500, 5., range(10)),
            (3500, 4., range(10)),
        ], sample_size=2)
        self.assertEqual(set(detected.nstar), {0, 1, 2, 3, 4})
