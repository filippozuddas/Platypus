"""How far up is the recorded X band usable? Bandpass of the upgraded receiver.

One file (first ON) per (night, node) from the 0000 product of the non-reserve X
nights (a single integration of 16, ~270 MB per file), reduced to one median power per coarse channel. Writes one PNG per night
and prints power above 10.6 GHz relative to 9.0-10.5 GHz.

Limit: this shows the filter/gain roll-off, not Tsys; node digitizer levels are
set independently, so read the shape inside each node as well as the steps.

    python scripts/debug/xband_bandpass.py \
        data/raw/gbt_0000_nightsplit_train.txt data/raw/gbt_0000_nightsplit_devcal.txt
"""
import re
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401 — bitshuffle filter of BL HDF5 files
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NIGHTS = ("60055", "60241", "60268")  # 60248/60249 are reserve: stay closed
NCOARSE = 64
OUT = Path("outputs/xband_bandpass")


def coarse_medians(spectrum, fch1, foff):
    """(centre MHz, median power) per coarse channel; drops DC spikes and tones."""
    power = np.median(spectrum.reshape(NCOARSE, -1), axis=1)
    freq = fch1 + foff * np.arange(spectrum.size)
    return freq.reshape(NCOARSE, -1).mean(axis=1), power


def main(manifests):
    f, p = coarse_medians(np.arange(128.0), 100.0, -1.0)
    assert f[0] == 99.5 and p[0] == 0.5 and len(f) == NCOARSE

    files = {}
    for manifest in manifests:
        for line in Path(manifest).read_text().split("\n"):
            if not line.strip():
                continue
            first = line.split()[0]
            m = re.search(r"(blc\d\d)_guppi_(\d{5})_", first)
            if m and m.group(2) in NIGHTS:
                files.setdefault((m.group(2), m.group(1)), first)

    OUT.mkdir(parents=True, exist_ok=True)
    for night in NIGHTS:
        nodes = []
        for (day, node), path in sorted(files.items()):
            if day != night:
                continue
            with h5py.File(path, "r") as h:
                data = h["data"]
                spectrum = data[0, 0, :]  # one integration is enough: 1M channels per median
                freq, power = coarse_medians(spectrum, data.attrs["fch1"], data.attrs["foff"])
            nodes.append((node, freq, power))
        if not nodes:
            print(f"{night}: no files")
            continue

        freq = np.concatenate([n[1] for n in nodes])
        power = np.concatenate([n[2] for n in nodes])
        ref = np.median(power[(freq >= 9000) & (freq < 10500)])
        print(f"\n{night}: {len(nodes)} nodes, {freq.min():.0f}-{freq.max():.0f} MHz")
        for lo in range(10600, 12400, 100):
            sel = (freq >= lo) & (freq < lo + 100)
            if sel.any():
                db = 10 * np.log10(np.median(power[sel]) / ref)
                print(f"  {lo}-{lo + 100} MHz: {db:+6.1f} dB")

        fig, ax = plt.subplots(figsize=(16, 4))
        for node, f_node, p_node in nodes:
            ax.plot(f_node, 10 * np.log10(p_node / ref), lw=0.8, label=node)
        for edge in (11200, 12000):
            ax.axvline(edge, color="k", ls=":", lw=0.8)
        ax.set(title=f"MJD {night}", xlabel="MHz", ylabel="dB vs 9.0-10.5 GHz")
        ax.legend(ncol=12, fontsize=6)
        fig.savefig(OUT / f"xband_{night}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
