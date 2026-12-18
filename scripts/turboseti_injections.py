"""
turboSETI on the injection catalog (freeze 07, addendum A6): the same
injections as the Platypus run, searched by turboSETI 2.3.2 with the settings
fixed in ``src/search/turboseti.py``, one outcome row per injection.

Per manifest row: read, with turboSETI's own reader, every coarse channel within
``REACH_CHANNELS`` of a site, in all six observations; search each once
without injection (OFF hits, ON hits without signal, SNR-0 controls); render
every injection of the chosen morphologies with ``build_patch`` and search each
distinct rendered ON coarse channel; run ``find_events`` at levels 1-3 on the
six hit tables of every injection; write ``turboseti.csv`` and ``DONE``.

CPU only. Searches run in a pool of ``--workers`` processes; the row's coarse
channels are staged as .npy files in ``<out_dir>/_scratch`` and removed after
the row. A row with ``DONE`` is skipped; an unfinished row is redone from the
start. The run directory is tied to one manifest, catalog, morphology set and
turboSETI configuration (provenance.json).

Usage (server, turboSETI 2.3.2 on PYTHONPATH):
    PYTHONPATH=.:<turbo_seti dir> python scripts/turboseti_injections.py \\
        --manifest data/raw/gbt_0000_nightsplit_devcal.txt \\
        --data_config configs/data/gbt_fine_nightsplit.yaml \\
        --catalog outputs/injection_catalogs/devcal_v1 \\
        --out_dir outputs/turboseti/devcal_v1 --rows 22 47 --workers 32
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from src.data.cache import load_manifest, sha256_file
from src.search.injection import Catalog, _obs_start_mjd, build_patch, cadence_key
from src.search.pipeline import read_cadence_meta
from src.search import turboseti as ts
from src.utils.provenance import write_provenance

#: The code that decides the outcomes; its sha256 goes to provenance.json and the addendum.
CODE = ("src/search/turboseti.py", "scripts/turboseti_injections.py")
ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data_config", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--morphologies", nargs="+", default=["narrowband_drift"])
    p.add_argument("--rows", type=int, nargs="+", default=None, help="default: the catalog's rows")
    p.add_argument("--sites", type=int, nargs="+", default=None,
                   help="only these site numbers in every row (tests; recorded in provenance)")
    p.add_argument("--workers", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    import turbo_seti
    from turbo_seti.find_doppler.turbo_seti_version import TURBO_SETI_VERSION
    if TURBO_SETI_VERSION != ts.TURBOSETI_VERSION:
        raise SystemExit(f"turboSETI {TURBO_SETI_VERSION}, the addendum fixes {ts.TURBOSETI_VERSION}")
    data_cfg = yaml.safe_load(args.data_config.read_text())
    fchans, tchans = data_cfg["frame"]["fchans"], data_cfg["frame"]["tchans"]
    catalog = Catalog(args.catalog)
    catalog.check_manifest(args.manifest)
    unknown = set(args.morphologies) - set(catalog.meta["morphologies"])
    if unknown:
        raise SystemExit(f"morphologies not in the catalog: {sorted(unknown)}")
    cadences = load_manifest(args.manifest)
    rows = args.rows if args.rows is not None else catalog.meta["rows"]
    nchans = catalog.meta["geometry"]["nchans"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    identity = {"manifest_sha256": sha256_file(args.manifest),
                "catalog_sites_sha256": catalog.meta["sites_sha256"],
                "morphologies": sorted(args.morphologies), "turboseti_version": TURBO_SETI_VERSION,
                "settings": ts.SETTINGS, "event_settings": ts.EVENT_SETTINGS, "levels": list(ts.LEVELS),
                "reach_channels": ts.REACH_CHANNELS, "nfpc": ts.NFPC, "sites": args.sites}
    prov_path = args.out_dir / "provenance.json"
    if prov_path.exists():
        if json.loads(prov_path.read_text())["run_identity"] != identity:
            raise SystemExit(f"{args.out_dir} belongs to another run; use another --out_dir")
    else:
        write_provenance(prov_path, {"data": data_cfg}, run_identity=identity,
                         turbo_seti_file=turbo_seti.__file__,
                         code_sha256={f: sha256_file(ROOT / f) for f in CODE},
                         manifest={"path": str(args.manifest), "n_rows": len(cadences)},
                         catalog=str(args.catalog))

    pool = mp.get_context("spawn").Pool(args.workers)
    for row in rows:
        row_dir = args.out_dir / f"row{row:03d}_{Path(cadence_key(cadences[row])).stem}"
        if (row_dir / "DONE").exists():
            print(f"row {row}: done, skipping")
            continue
        t0 = time.time()
        shutil.rmtree(row_dir, ignore_errors=True)
        scratch = args.out_dir / "_scratch" / f"row{row:03d}"
        shutil.rmtree(scratch, ignore_errors=True)
        dat_dir = row_dir / "dat"
        dat_dir.mkdir(parents=True)
        scratch.mkdir(parents=True)

        paths = [str(p) for p in cadences[row]]
        mjd = [_obs_start_mjd(p) for p in paths]
        if any(b <= a for a, b in zip(mjd, mjd[1:])):
            raise SystemExit(f"row {row}: observations not in time order; find_events needs ABACAD")
        meta = read_cadence_meta(Path(paths[0]))
        injs = [i for i in catalog.injections(row=row) if i.morphology in args.morphologies
                and (args.sites is None or i.site in args.sites)]
        site_c0 = {i.site: i.window_c0 for i in injs}
        site_cc = {s: ts.coarse_channels(c0, c0 + fchans, margin=ts.REACH_CHANNELS, nchans=nchans)
                   for s, c0 in site_c0.items()}
        ccs = sorted(set().union(*site_cc.values()))

        # turboSETI's own read of the coarse channels; staged for the workers.
        spectra, base = {}, {}
        for i, p in enumerate(paths):
            fd = ts.find_doppler(p, out_dir=str(dat_dir))
            if fd.n_coarse_chan != ts.SETTINGS["n_coarse_chan"] or fd.data_handle.header["NAXIS1"] != nchans:
                raise SystemExit(f"{p}: unexpected geometry {fd.n_coarse_chan} x {fd.data_handle.header['NAXIS1']}")
            for cc in ccs:
                datah5, sp, drift_indices = ts.load_coarse(fd, cc)
                if sp.shape[1] != ts.NFPC:
                    raise SystemExit(f"{p} coarse channel {cc}: {sp.shape}")
                npy, pkl = scratch / f"o{i}_c{cc}.npy", scratch / f"o{i}_c{cc}.pkl"
                np.save(npy, sp)
                pkl.write_bytes(pickle.dumps((datah5, drift_indices)))
                spectra[(i, cc)] = np.load(npy, mmap_mode="r")
                base[(i, cc)] = (p, cc, str(npy), str(pkl))
        windows = ts.CoarseWindows(spectra, len(paths), fchans, tchans)
        # The windows rendered here must be the raw data the Platypus run rendered on (h5py).
        for i, p in enumerate(paths):
            with h5py.File(p, "r") as f:
                for c0 in site_c0.values():
                    if not np.array_equal(np.asarray(f["data"][:, 0, c0:c0 + fchans], dtype=np.float32),
                                          windows.raw_block(c0, c0 + fchans)[i]):
                        raise SystemExit(f"row {row} obs {i} window {c0}: turboSETI read != h5py read")
        t_load = time.time() - t0

        tasks = {f"bg_o{i}_c{cc}": (*base[(i, cc)], None, 0, str(dat_dir / f"bg_o{i}_c{cc}.dat"))
                 for i, cc in base}
        records = []
        for inj in injs:
            patch, rec = build_patch(windows, inj, data_cfg, fch1_mhz=meta["fch1_mhz"], foff_mhz=meta["foff_mhz"])
            keys = {}
            if rec["span_lo"] is not None:
                for i in inj.on_indices:
                    for cc, off, s, e in ts.split_block(patch.c0, patch.c1):
                        part = np.ascontiguousarray(patch.data[i][:, s:e])
                        key = f"r_o{i}_c{cc}_" + hashlib.sha256(f"{off}:".encode() + part.tobytes()).hexdigest()[:16]
                        if key not in tasks:
                            np.save(scratch / f"{key}.npy", part)
                            tasks[key] = (*base[(i, cc)], str(scratch / f"{key}.npy"), off, str(dat_dir / f"{key}.dat"))
                        keys[(i, cc)] = key
            records.append((inj, rec, keys))
        for _ in pool.imap_unordered(ts.run_task, list(tasks.values())):
            pass
        t_search = time.time() - t0 - t_load

        hits = {k: ts.read_hits(t[-1]) for k, t in tasks.items()}
        out = []
        for inj, rec, keys in records:
            c0 = site_c0[inj.site]
            tables = [ts.obs_table([hits[keys.get((i, cc), f"bg_o{i}_c{cc}")] for cc in site_cc[inj.site]], i,
                                   c0 - ts.REACH_CHANNELS, c0 + fchans + ts.REACH_CHANNELS)
                      for i in range(len(paths))]
            events = {lv: ts.find_events(tables, lv) for lv in ts.LEVELS}
            control = rec["span_lo"] is None
            lo, hi = (rec["window_c0"], rec["window_c1"]) if control else (rec["span_lo"], rec["span_hi"])
            sky = None if control else float(rec["drift_rate"]) * float(np.sign(meta["foff_mhz"]))
            out.append({"injection_id": inj.injection_id, "row": inj.row, "site": inj.site,
                        "morphology": inj.morphology, "snr": inj.snr, "on_pattern": inj.on_pattern,
                        "control": control, "window_c0": inj.window_c0, "region_lo": lo, "region_hi": hi,
                        "freq_mhz_at_span_lo": rec.get("freq_mhz_at_span_lo"),
                        "freq_mhz_at_span_hi": rec.get("freq_mhz_at_span_hi"),
                        "drift_rate": rec.get("drift_rate"), "sky_drift": sky,
                        "intensity": rec.get("intensity"),
                        "coarse_channels": " ".join(map(str, site_cc[inj.site])),
                        **ts.verdict(events, lo, hi, sky)})
        pd.DataFrame(out).to_csv(row_dir / "turboseti.csv", index=False)
        timing = {"load_s": round(t_load, 1), "search_s": round(t_search, 1),
                  "events_s": round(time.time() - t0 - t_load - t_search, 1),
                  "n_coarse_channels": len(ccs), "n_searches": len(tasks), "n_injections": len(out)}
        (row_dir / "DONE").write_text(json.dumps(timing, indent=2))
        shutil.rmtree(scratch)
        print(f"row {row}: {timing}", flush=True)
    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
