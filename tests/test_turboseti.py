"""turboSETI comparison: coarse-channel geometry, the rendering path shared with
the Platypus run, and the recovery verdict (turboSETI itself is not needed)."""

import numpy as np
import pandas as pd
import pytest
import yaml

from src.search import turboseti as ts
from src.search.injection import Catalog, build_catalog, build_patch
from src.search.pipeline import CadenceWindows

NFPC, NCHANS, FCHANS, TCHANS, NTIME = 4096, 4 * 4096, 1024, 96, 16


def test_coarse_channels_and_split():
    assert ts.coarse_channels(5000, 6024, margin=1024, nchans=NCHANS, nfpc=NFPC) == [0, 1]
    assert ts.coarse_channels(4096 + 1100, 4096 + 2124, margin=1024, nchans=NCHANS, nfpc=NFPC) == [1]
    assert ts.coarse_channels(0, 1024, margin=1024, nchans=NCHANS, nfpc=NFPC) == [0]
    assert ts.coarse_channels(NCHANS - 1024, NCHANS, margin=1024, nchans=NCHANS, nfpc=NFPC) == [3]
    assert ts.split_block(3900, 4924, NFPC) == [(0, 3900, 0, 196), (1, 0, 196, 1024)]
    assert ts.split_block(100, 1124, NFPC) == [(0, 100, 0, 1024)]


def test_coarse_windows_render_like_the_platypus_run(tmp_path):
    with open("configs/data/gbt_fine_nightsplit.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["raw"]["nchans"] = NCHANS
    manifest = tmp_path / "m.txt"
    manifest.write_text(" ".join(f"/d/o{o}.h5" for o in range(6)) + "\n")
    build_catalog(tmp_path / "c", manifest=manifest, data_cfg=cfg, seed=3, morphologies=["narrowband_drift"],
                  snr_list=[0, 30], on_patterns=["3on", "2on_24"], n_sites=6)
    rng = np.random.default_rng(0)
    obs = [rng.chisquare(64, (NTIME, NCHANS)).astype(np.float32) for _ in range(6)]
    spectra = {(i, k): obs[i][:, k * NFPC:(k + 1) * NFPC] for i in range(6) for k in range(NCHANS // NFPC)}
    coarse = ts.CoarseWindows(spectra, 6, FCHANS, TCHANS, nfpc=NFPC)
    with CadenceWindows(obs, tmp_path / "s", "t", fchans=FCHANS, tchans=TCHANS, stride=512,
                        preproc=cfg["preprocessing"]) as full:
        np.testing.assert_array_equal(coarse.raw_block(3900, 4924), full.raw_block(3900, 4924))
        for inj in Catalog(tmp_path / "c").injections():
            a, ra = build_patch(coarse, inj, cfg, fch1_mhz=8000.0, foff_mhz=-2.79e-6)
            b, rb = build_patch(full, inj, cfg, fch1_mhz=8000.0, foff_mhz=-2.79e-6)
            assert ra == rb and set(a.data) == set(b.data)
            for i in a.data:
                np.testing.assert_array_equal(a.data[i], b.data[i])


def _hits(chans, drifts, status="on_table_1"):
    return pd.DataFrame({"abs_chan": chans, "DriftRate": drifts, "SNR": np.arange(len(chans)) + 11.0,
                         "status": status})


def test_verdict_counts_hits_in_the_region_only():
    l1 = _hits([90, 100, 199, 200], [0.3, -0.3, 0.31, 0.3])
    events = {1: l1, 2: l1.iloc[1:3], 3: l1.iloc[[2]]}
    v = ts.verdict(events, 100, 200, sky_drift=0.3)
    assert (v["rec_l1"], v["rec_l2"], v["rec_l3"], v["rec_l3_drift"]) == (True, True, True, True)
    assert v["n_l1_hits_in_region"] == 2 and v["best_chan"] == 199
    assert not ts.verdict(events, 100, 200, sky_drift=-0.3)["rec_l3_drift"]
    none = ts.verdict({1: None, 2: None, 3: None}, 100, 200, sky_drift=0.3)
    assert not any(none[f"rec_l{lv}"] for lv in ts.LEVELS) and none["best_snr"] is None


def test_obs_table_numbers_hits_uniquely_across_the_cadence():
    a = ts.obs_table([_hits([1, 2], [0.1, 0.1]), _hits([], []), _hits([5, 9], [0.1, 0.1])], obs=0, lo=0, hi=9)
    b = ts.obs_table([_hits([7], [0.1])], obs=2, lo=0, hi=9)
    assert list(a.abs_chan) == [1, 2, 5]
    assert len(ts.obs_table([_hits([20], [0.1])], obs=4, lo=0, hi=9)) == 0
    assert not set(a.TopHitNum) & set(b.TopHitNum)
