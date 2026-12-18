"""
turboSETI on the injection catalog: the comparison with traditional narrowband
SETI asked by Vishal (2026-12-14), injection recovery only.

Unit of work: one coarse channel of one observation. turboSETI searches every
coarse channel on its own (``find_doppler.search_coarse_channel``: its own data,
median and standard deviation, hits and top-hit suppression), so searching the
coarse channels around a site gives the hits a whole-file run gives there.

Data path. turboSETI reads each coarse channel with its own reader
(``load_the_data``). An injection is rendered by :func:`build_patch`, unchanged,
on the raw window taken from those spectra (:class:`CoarseWindows`), so it is the
same rendering the Platypus run made; the rendered ON block is written into a
copy of the spectra in memory and ``search_coarse_channel`` runs on it through
its ``dataloader`` hook. No injected file is written. One whole-file run on a
real file must give the same hits (``docs/research/2026-12-15``, equivalence
check) before this is trusted.

Events: turboSETI's own ``find_events`` on the hit tables of the six
observations, in cadence order. Two departures, both declared:

* the hit tables of an injection hold only the hits within ``REACH_CHANNELS``
  of its site's window; ``find_events`` relates hits only within ~7.5 kHz
  (``REACH_CHANNELS``), so hits farther away cannot change the verdict on the
  injection's region;
* ``TopHitNum`` is renumbered to be unique across the six tables. turboSETI
  numbers hits per file and its event listing drops a followed table whose first
  hit number was already seen in another file, so whether an event is listed
  would depend on the hits of the 60 coarse channels not searched here.

Recovered (freeze 07, addendum A6): a hit returned by ``find_events`` whose
absolute channel (coarse channel x fine channels per coarse channel + index)
lies in the injection's region ``[region_lo, region_hi)``, the same region the
Platypus run associates candidates with; no drift condition.
"""

from __future__ import annotations

import contextlib
import io
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: Fine channels per coarse channel in the 0000 product (2**26 channels, 64 coarse).
NFPC = 2 ** 20

#: turboSETI settings fixed in the addendum (Choza et al. 2024: S/N 10, +-4 Hz/s).
TURBOSETI_VERSION = "2.3.2"
SETTINGS = dict(snr=10.0, max_drift=4.0, min_drift=0.00001, n_coarse_chan=64,
                blank_dc=True, gpu_backend=False, precision=1)
EVENT_SETTINGS = dict(on_off_first="ON", check_zero_drift=False, SNR_cut=None,
                      min_drift_rate=None, max_drift_rate=None, complex_cadence=False)
LEVELS = (1, 2, 3)
#: Channels around a site's window whose hits can change its verdict: an event
#: followed from the first ON can move by up to 4 Hz/s x ~1280 s plus a
#: +-2 x 4 Hz/s x 292 s window (~7.5 kHz, ~2700 channels); OFF rejection reaches
#: +-1.17 kHz. Coarse channels are searched, and hit tables kept, this far out.
REACH_CHANNELS = 4096
#: Secondary "drift matched" verdict: |turboSETI drift - injected sky drift| within
#: four of turboSETI's drift steps (4 x 0.0102 Hz/s on the 0000 product).
DRIFT_TOL_HZ_S = 4 * 2.7939677238464355 / (15 * 18.25361108)


def coarse_channels(c0: int, c1: int, *, margin: int, nchans: int, nfpc: int = NFPC) -> List[int]:
    """Coarse channels touched by channels ``[c0 - margin, c1 + margin)``."""
    lo, hi = max(0, c0 - margin), min(nchans, c1 + margin)
    return list(range(lo // nfpc, (hi - 1) // nfpc + 1))


def split_block(c0: int, c1: int, nfpc: int = NFPC) -> List[Tuple[int, int, int, int]]:
    """``(coarse channel, start in it, start in the block, stop in the block)`` of ``[c0, c1)``."""
    parts, c = [], c0
    while c < c1:
        k = c // nfpc
        e = min(c1, (k + 1) * nfpc)
        parts.append((k, c - k * nfpc, c - c0, e - c0))
        c = e
    return parts


class CoarseWindows:
    """What :func:`build_patch` needs of a cadence (``fchans``, ``tchans``,
    ``raw_block``), served from coarse-channel spectra ``{(obs, cc): (ntime, nfpc)}``."""

    def __init__(self, spectra: Dict[Tuple[int, int], np.ndarray], n_obs: int,
                 fchans: int, tchans: int, nfpc: int = NFPC):
        self.spectra, self.n_obs, self.fchans, self.tchans, self.nfpc = spectra, n_obs, fchans, tchans, nfpc

    def raw_block(self, c0: int, c1: int) -> np.ndarray:
        return np.stack([np.concatenate([self.spectra[(i, k)][:, a:a + (e - s)]
                                         for k, a, s, e in split_block(c0, c1, self.nfpc)], axis=1)
                         for i in range(self.n_obs)])


# ----------------------------------------------------------------- turboSETI calls
class _Loader:
    """``dataloader`` for ``search_coarse_channel``: hands over prepared data once."""

    def __init__(self, item):
        self.item = item

    def get(self):
        return self.item


def find_doppler(path: str, out_dir: str):
    """A turboSETI ``FindDoppler`` on one file with the fixed settings (header only)."""
    from turbo_seti.find_doppler.find_doppler import FindDoppler
    with contextlib.redirect_stdout(io.StringIO()):
        return FindDoppler(path, out_dir=out_dir, log_level_int=logging.WARNING, **SETTINGS)


def cchan_dict(fd, cc: int) -> dict:
    [d] = [d for d in fd.data_handle.cchan_list if d["cchan_id"] == cc]
    return d


def load_coarse(fd, cc: int):
    """turboSETI's own read of one coarse channel: ``(datah5, spectra, drift_indices)``."""
    from turbo_seti.find_doppler.find_doppler import load_the_data
    return load_the_data(cchan_dict(fd, cc), fd.kernels.precision)


def search(fd, cc: int, datah5, spectra: np.ndarray, drift_indices, dat_path: str) -> None:
    """``search_coarse_channel`` on ``spectra`` (copied: turboSETI edits it in place),
    writing its hits to ``dat_path`` as ``FindDoppler.search`` would."""
    from turbo_seti.find_doppler.file_writers import FileWriter, LogWriter
    from turbo_seti.find_doppler.find_doppler import search_coarse_channel
    header = dict(fd.data_handle.header, max_drift_rate=fd.max_drift)
    with contextlib.redirect_stdout(io.StringIO()):
        search_coarse_channel(cchan_dict(fd, cc), fd,
                              dataloader=_Loader((datah5, np.array(spectra, copy=True), drift_indices)),
                              filewriter=FileWriter(dat_path, header),
                              logwriter=LogWriter(dat_path[:-4] + ".log"))


_FD: dict = {}


def run_task(task: tuple) -> str:
    """Pool worker: one coarse-channel search.

    ``task = (path, cc, spectra_npy, meta_pkl, block_npy, offset, dat_path)``:
    the coarse channel's spectra and turboSETI's ``(datah5, drift_indices)`` as
    saved by the driver, and optionally a rendered block to write at ``offset``.
    """
    import pickle
    path, cc, spectra_npy, meta_pkl, block_npy, offset, dat_path = task
    if path not in _FD:
        _FD[path] = find_doppler(path, out_dir=str(dat_path).rsplit("/", 1)[0])
    with open(meta_pkl, "rb") as f:
        datah5, drift_indices = pickle.load(f)
    spectra = np.load(spectra_npy)
    if block_npy is not None:
        block = np.load(block_npy)
        spectra[:, offset:offset + block.shape[1]] = block
    search(_FD[path], cc, datah5, spectra, drift_indices, dat_path)
    return dat_path


def read_hits(dat_path: str, nfpc: int = NFPC) -> pd.DataFrame:
    """turboSETI's ``read_dat``, plus the absolute channel of each hit."""
    from turbo_seti.find_event.find_event import read_dat
    t = read_dat(dat_path)
    if len(t):
        t["abs_chan"] = t["CoarseChanNum"].astype(np.int64) * nfpc + t["ChanIndx"].astype(np.int64)
    return t


def obs_table(parts: Sequence[pd.DataFrame], obs: int, lo: int, hi: int) -> pd.DataFrame:
    """The hit table of one observation from its coarse channels (in channel order),
    kept to channels ``[lo, hi)``, with ``TopHitNum`` unique across the cadence
    (see the module notes)."""
    non_empty = [p[(p["abs_chan"] >= lo) & (p["abs_chan"] < hi)] for p in parts if len(p)]
    non_empty = [p for p in non_empty if len(p)]
    t = pd.concat(non_empty, ignore_index=True) if non_empty else parts[0].iloc[:0].copy()
    if len(t):
        t["TopHitNum"] = obs * 10 ** 7 + np.arange(1, len(t) + 1)
    return t


def find_events(tables: Sequence[pd.DataFrame], level: int) -> Optional[pd.DataFrame]:
    """turboSETI's ``find_events`` on in-memory hit tables, one per observation
    in cadence order (ON first). Not thread-safe: it swaps ``read_dat`` meanwhile."""
    from turbo_seti.find_event import find_event as fe
    keys = [f"obs{i}" for i in range(len(tables))]
    lookup = dict(zip(keys, tables))
    original = fe.read_dat
    fe.read_dat = lambda k: lookup[k].copy()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return fe.find_events(keys, filter_threshold=level, **EVENT_SETTINGS)
    finally:
        fe.read_dat = original


def verdict(events: Dict[int, Optional[pd.DataFrame]], lo: int, hi: int,
            sky_drift: Optional[float]) -> dict:
    """Per-level recovery of the region ``[lo, hi)`` and the brightest level-1 hit in it."""
    def inside(t):
        return t[(t["abs_chan"] >= lo) & (t["abs_chan"] < hi)] if t is not None and len(t) else None

    hits = {lv: inside(events[lv]) for lv in LEVELS}
    out = {f"rec_l{lv}": hits[lv] is not None and len(hits[lv]) > 0 for lv in LEVELS}
    l3 = hits[3]
    out["rec_l3_drift"] = bool(out["rec_l3"] and sky_drift is not None and
                               (np.abs(l3["DriftRate"] - sky_drift) <= DRIFT_TOL_HZ_S).any())
    l1 = hits[1]
    out["n_l1_hits_in_region"] = 0 if l1 is None else len(l1)
    best = None if l1 is None or not len(l1) else l1.loc[l1["SNR"].idxmax()]
    out.update(best_snr=None if best is None else float(best["SNR"]),
               best_drift=None if best is None else float(best["DriftRate"]),
               best_chan=None if best is None else int(best["abs_chan"]),
               best_obs=None if best is None else str(best["status"]))
    return out
