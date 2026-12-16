"""Fine (0.5 mm) version of the brain, used by the "fine" simulator (mri/fine_sim.py).

Why: phantom.npz is the same brain sampled every 2 mm (KomaMRI brain_phantom2D, ss=4),
so every pixel is one pure tissue. A real voxel is a mix of tissues (partial volume), and
the scanner sees the object only through its k-space samples. Simulating the object on a
4x finer grid and sampling only the 2 mm k-space gives both.

Source: KomaMRI.jl, KomaMRIBase/src/datatypes/phantom/brain2D.mat (BrainWeb label map,
0.5 mm, Aubert-Broche et al. 2006). Only the axial label map is used, cropped so that fine
pixel (4r, 4c) is exactly coarse pixel (r, c) of phantom.npz (checked below).

Run once (needs the downloaded .mat):
    python phantom/make_phantom_fine.py path/to/brain2D.mat
It writes phantom/brain_labels_fine.npz (labels only, a few hundred kB). The tissue values
are applied in mri/fine_sim.py, so they can be changed without rebuilding this file.
"""

import sys

import numpy as np
import scipy.io as sio

FACTOR = 4                  # 2 mm / 0.5 mm
ROW0, COL0 = 20, 12         # crop offset: fine (4r + ROW0_raw) ... see check below


def build(mat_path, coarse_path="phantom/phantom.npz", out="phantom/brain_labels_fine.npz"):
    raw = sio.loadmat(mat_path)["axial"].astype(np.uint8)
    coarse = np.load(coarse_path)
    ny, nx = coarse["PD"].shape
    lab = raw[ROW0:ROW0 + FACTOR * ny, COL0:COL0 + FACTOR * nx]
    assert lab.shape == (FACTOR * ny, FACTOR * nx), lab.shape

    # check: the 2 mm phantom must be exactly every 4th fine pixel (same tissue codes)
    koma_pd = {23: 1, 46: .86, 70: .77, 93: 1, 116: 1, 139: 1, 162: 0, 185: 0, 209: .77, 232: 1, 255: .77}
    pd_fine = np.vectorize(lambda v: koma_pd.get(int(v), 0.0))(lab[::FACTOR, ::FACTOR])
    pd_coarse = coarse["PD"].copy()
    pd_coarse[coarse["tumor_mask"]] /= 1.15                     # undo the tumor change of make_phantom.py
    err = np.abs(pd_fine - pd_coarse).max()
    assert err < 1e-6, f"fine labels do not line up with phantom.npz (max PD diff {err})"

    np.savez_compressed(out, labels=lab, factor=FACTOR,
                        pixel_size_m=float(coarse["pixel_size_m"]) / FACTOR,
                        source="KomaMRI brain2D.mat (BrainWeb), axial, 0.5 mm")
    print(f"saved {out}: {lab.shape}, 0.5 mm; lines up exactly with {coarse_path}")


if __name__ == "__main__":
    build(sys.argv[1])
