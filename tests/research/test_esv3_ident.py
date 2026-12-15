"""ES-v3 identifiability simulation: noise-free learners give the estimands their accounts predict; routing; gates."""
import math

import numpy as np

from wf.research.esv3 import ident as I

LN8 = math.log(8)


class NoNoise:
    def __enter__(self):
        self.old = (I.SD_N, I.SD_G_OPEN.copy(), I.SD_G_OS, I.SD_G_SETTLED, I.G_SEED_SD)
        I.SD_N, I.SD_G_OPEN, I.SD_G_OS, I.SD_G_SETTLED, I.G_SEED_SD = 0.0, I.SD_G_OPEN * 0, 0.0, 0.0, 0.0
        return self

    def __exit__(self, *a):
        I.SD_N, I.SD_G_OPEN, I.SD_G_OS, I.SD_G_SETTLED, I.G_SEED_SD = self.old


class FixedSettled:
    """Settled registration without seed noise (the rng normal draws are replaced by zeros)."""
    def normal(self, loc, scale, size=None):
        return np.zeros(size) if size is not None else 0.0


def estimands(acc):
    rng = FixedSettled()
    cs, ch = I.seed_arm(rng, "CS", acc, 0.0), I.seed_arm(rng, "CH", acc, 0.0)
    return (I.gate_D(cs)[0], I.gate_D(ch)[0], ch["G_os"] - ch["G_set"][0],
            float(np.mean(cs["G_open"][I.DEEP]) - np.mean(ch["G_open"][I.DEEP])))


def test_noise_free_predictions_of_each_account():
    with NoNoise():
        dcs, dch, sch, h = estimands({})                                       # counteraction
        assert abs(dcs) < 1e-9 and abs(dch) < 1e-9 and abs(sch) < 1e-9 and abs(h) < 1e-9
        dcs, dch, sch, h = estimands(dict(delta=0.5))                          # suppression
        assert abs(dch - 0.5 * LN8) < 1e-6 and abs(dcs - 0.5 * LN8) < 1e-6 and abs(h) < 1e-9 and sch > 1.0
        dcs, dch, sch, h = estimands(dict(rho=0.3))                            # data support
        assert abs(dch) < 1e-6 and abs(sch) < 1e-6 and abs(h - 0.7 * LN8) < 1e-6 and dcs > 1.0
        dcs, dch, sch, h = estimands(dict(curve="accel", par=0.01))            # accelerating attenuation: on the curve
        assert abs(dcs) < 0.05 and abs(dch) < 0.05 and abs(h) < 1e-9
        dcs, dch, sch, h = estimands(dict(curve="exp", par=0.1))
        assert abs(dch) < 0.05


def test_floor_and_clamping_gates():
    rng = np.random.default_rng(1)
    assert I.study(rng, 16, dict(F=-12.0))["row"] == "V.0f"
    assert I.study(rng, 16, dict(mu_s=18.0))["row"] == "V.0"


def test_rows_for_clear_cases():
    rng = np.random.default_rng(2)
    assert I.study(rng, 32, dict(delta=1.0))["row"] in ("V.1", "V.1h")
    assert I.study(rng, 64, dict(rho=0.0))["row"] == "V.2"
    assert I.route({"D_CH": "no difference", "S_CH": "no difference", "H": "no difference"}, 0.0) == "V.3"
    assert I.route({"D_CH": "difference+", "S_CH": "difference+", "H": "difference+"}, 0.0) == "V.4"
    assert I.route({"D_CH": "difference+", "S_CH": "difference+", "H": "no difference"}, 0.3) == "V.0"


def test_revised_design_symmetric_holdout_and_gates():
    """ident2 (after the review): under symmetric hold-out a learner that only fits the data and generalizes alike has
    D near 0 at every in-range route; suppression gives D = delta * curve; shallow routes are gated out."""
    from wf.research.esv3 import ident2 as J
    old = (J.SD_N, J.SD_G_SHALLOW.copy(), J.SD_G_DEEP, J.SD_G_SET)
    J.SD_N, J.SD_G_SHALLOW, J.SD_G_DEEP, J.SD_G_SET = 0.0, J.SD_G_SHALLOW * 0, 0.0, 0.0
    try:
        rng = FixedSettled()
        for acc, want in ((dict(rho=0.3, rho_cs_set=0.1), 0.0), (dict(), 0.0), (dict(delta=0.5), 0.5 * LN8)):
            d = J.route_D(J.seed_arm(rng, "CH", acc, 0.0, 1.0))
            assert np.allclose(d, want, atol=1e-6), (acc, d)
        d = J.route_D(J.seed_arm(rng, "CH", dict(mu_s={"os": 3.0, "ex": 3.0, "lock": 1.5}), 0.0, 1.0))
        assert np.all(np.isnan(d))
        # a sharp threshold at the settled level: the dense ladder keeps D small
        d = J.route_D(J.seed_arm(rng, "CH", dict(curve="threshold", par=(10.0, 0.3)), 0.0, 1.0))
        assert np.all(np.abs(d) < 0.25), d
    finally:
        J.SD_N, J.SD_G_SHALLOW, J.SD_G_DEEP, J.SD_G_SET = old
    assert J.study(np.random.default_rng(5), 32, dict(mu=15.0))["row"] == "V.0"
