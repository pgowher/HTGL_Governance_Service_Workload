"""Post-review checks needing only the bundled calibrated inputs (unittest).
Does not replace the full pytest suite or hardware execution.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bursts
import model
import revision_sensitivity as revision
import pipeline_v2


class RevisionChecks(unittest.TestCase):
    def test_aligned_boundary_grid(self):
        checks = revision.aligned_boundary_checks()
        self.assertEqual(len(checks),84)
        self.assertLess(checks.abs_difference.max(),1e-9)

    def test_idc_poisson_limits_and_spreading(self):
        self.assertAlmostEqual(bursts.idc_cluster(1,86400,1,1,60,60),1)
        self.assertAlmostEqual(bursts.idc_cluster(10,0,5,25,60,900),1)
        self.assertAlmostEqual(bursts.idc_cluster(1,86400,5,25,0,60),26/6)
        self.assertLess(bursts.idc_cluster(1,86400,5,25,60,60),26/6)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            bursts.par_aligned(.26,60,90,1)
        with self.assertRaises(ValueError):
            bursts.idc_cluster(1,1,2,4,90,60)

    def test_abandonment_replaces_rejections(self):
        p = bursts.headline_inputs("Australia (NECF regions)","consent")
        baseline = model.component_rates(p)
        grants = p.n_consumers*p.consents_per_consumer/p.consent_lifetime_days
        ratio = bursts.regime_shift_multipliers()["cdr_energy_abandonments_per_completed_2026"]
        storm = bursts.abandonment_storm_rates(p, ratio)
        self.assertTrue(np.isclose(storm["failed"],baseline["failed"]
                                    - grants*p.consent_rejection_rate/(1-p.consent_rejection_rate)
                                    + grants*ratio))
        self.assertAlmostEqual(float(sum(storm.values())/sum(baseline.values())),2.855896449,places=7)
        core = sum(storm[x] for x in ("consent","authz","failed","revocation","der"))
        self.assertTrue(np.isclose(storm["checkpoint"],max(model.actors(p)*86400/p.checkpoint_interval_s,
                                                          core/p.checkpoint_batch_max)))

    def test_independent_error_policy(self):
        table = revision.failure_policy_sensitivity(model.calibration())
        r = table.query('case=="Australia (NECF regions)" and granularity=="consent"').iloc[0]
        self.assertAlmostEqual(r.independent_error_events_per_s,10.8213,places=4)
        self.assertAlmostEqual(r.independent_request_over_consent,48.882,delta=.001)

    def test_actor_scaling_reference(self):
        table = revision.actor_scaling_sensitivity(model.calibration())
        reference = table.query("consumers==7000000")
        self.assertTrue(np.allclose(reference.estimated_actors,115))
        r = table.query("consumers==450000000 and beta==0.52").iloc[0]
        self.assertAlmostEqual(r.estimated_actors,1002.11,places=2)
        self.assertAlmostEqual(r.mean_events_per_s,100.3912,places=4)

    def test_distribution_sensitivity(self):
        table = pd.read_csv(ROOT/"data/model/distribution_sensitivity.csv")
        r = table.query('case=="Australia (NECF regions)" and granularity=="session"').iloc[0]
        self.assertAlmostEqual(r.triangular_p95_over_p5,1.6891,places=4)
        self.assertTrue((table.triangular_p95_over_p5 > 1).all())

    def test_archived_calibration_fingerprints(self):
        pipeline_v2.verify_bundled_calibration()

    def test_protocol_guard(self):
        spec = importlib.util.spec_from_file_location("legacy_analyze",ROOT/"bench/v2/analyze_v2.py")
        a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"protocol.json"; p.write_text("{}")
            d=Path(tmp)/"digest.txt"
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError):
                a.validate_protocol_digests({"pg":h},p,d)
            d.write_text(h+"  protocol.json\n")
            a.validate_protocol_digests({"pg":h,"trillian":h,"fabric":h},p,d)
            with self.assertRaises(RuntimeError):
                a.validate_protocol_digests({"pg":h,"trillian":"bad"},p,d)
            p.write_text('{"changed":true}')
            with self.assertRaises(RuntimeError):
                a.validate_protocol_digests({"pg":h},p,d)

    def test_corrected_simulation_output(self):
        d=pd.read_csv(ROOT/"data/model/burst_simulation.csv")
        c=d.loc[d.mechanism=="cluster IDC"]
        self.assertTrue(np.allclose(c.idc_closed_form,[5.949768347,19.026210469],rtol=1e-8))
        self.assertLess(d.relative_gap.abs().max(),.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
