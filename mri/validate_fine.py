"""Checks of the "fine" simulator (mri/fine_sim.py) with a known answer.

Run:  python -m mri.validate_fine
"""
import copy

import numpy as np
import yaml
from scipy import ndimage

from mri.fine_sim import FineScanner
from mri.gre_sequence import design_gre_sequence
from mri.kspace import kspace_to_image
from recon.thermometry import estimate_shifts, phase_to_temperature

cfg = yaml.safe_load(open("configs/baseline.yaml", encoding="utf-8"))
cfg["scan"].update(b0_inhomogeneity=False, b0_drift_hz_per_s=0.0, motion=False)
ph = np.load("phantom/phantom.npz")
seq, meta = design_gre_sequence(cfg, output_path="mri/gre_sequence.seq")
ny, nx = meta["matrix_y"], meta["matrix_x"]
zero_field = np.zeros((ny, nx))
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


sc = FineScanner(cfg, ph, seq, meta, zero_field)
t37 = lambda t: np.full((ny, nx), 37.0)
base = kspace_to_image(sc.acquire(0.0, t37))
mag = np.abs(base)

# 1. the 2 mm image of the 0.5 mm object lands on the phantom grid: compare the water-only
#    image with the expected one (fine magnitude at TE averaged over each 2 mm pixel)
water_only = copy.copy(sc)
water_only.M = np.where(sc.water, sc.M, 0)
img_w = np.abs(kspace_to_image(water_only.acquire(0.0, t37)))
expect_fine = np.abs(water_only.M) * np.exp(-meta["TE_s"] * sc.r2s)
w = np.array([0.5, 1, 1, 1, 0.5]) / 4                     # 2 mm box centered on fine pixel 4r
expect = ndimage.correlate(expect_fine, np.outer(w, w), mode="constant")[::4, ::4]
corr = np.corrcoef(img_w.ravel(), expect.ravel())[0, 1]
shift = estimate_shifts(np.stack([expect, img_w]), np.ones_like(ph["valid"]))[1]
check("image on the phantom grid", np.abs(shift).max() < 0.1 and corr > 0.95,
      f"shift vs expected {shift.round(2)} px, corr {corr:.3f}")

# 2. uniform +10 degC in water -> +10 degC from the phase difference
inner = ndimage.binary_erosion(np.isin(ph["label"], [0, 1]) & ~ph["fat_mask"] & ph["valid"], iterations=3)
inner &= mag > 0.3 * mag.max()
def uniform_heating(s):
    b = kspace_to_image(s.acquire(0.0, t37))
    h = kspace_to_image(s.acquire(0.0, lambda t: np.full((ny, nx), 47.0)))
    return phase_to_temperature(np.angle(h * np.conj(b)), meta["TE_s"], meta["B0_T"])[inner] - 10
e = uniform_heating(water_only)
check("uniform +10 degC, no fat", abs(np.median(e)) < 0.01 and np.percentile(np.abs(e), 95) < 0.05,
      f"median {np.median(e):+.3f}, p95 |err| {np.percentile(np.abs(e), 95):.3f} degC in {inner.sum()} px")
# with fat: unheated fat leaks into brain pixels through the PSF (paper p. 12: pixels with
# a partial volume of fat give wrong temperatures). Expected: small, but clearly > 0.
e = uniform_heating(sc)
check("fat partial volume error is present", 0.1 < np.percentile(np.abs(e), 95) < 1.0,
      f"p95 |err| {np.percentile(np.abs(e), 95):.3f} degC (brain pixels >= 6 mm from fat)")

# 3. fat is displaced along the readout by |cs| / pixel bandwidth
bw = 1.0 / (meta["adc_dwell_s"] * nx)
expect = 3.4e-6 * 42.58e6 * meta["B0_T"] / bw
no_cs = copy.copy(sc)
no_cs.cs_hz = np.zeros_like(sc.cs_hz)
fat_fine = sc.obj["cs_ppm"] != 0
only_fat = copy.copy(sc); only_fat.M = np.where(fat_fine, sc.M, 0)
nofat_shift = copy.copy(no_cs); nofat_shift.M = only_fat.M
a = np.abs(kspace_to_image(only_fat.acquire(0.0, t37)))
b = np.abs(kspace_to_image(nofat_shift.acquire(0.0, t37)))
s = estimate_shifts(np.stack([b, a]), np.ones_like(ph["valid"]))[1]
check("fat chemical-shift displacement", abs(abs(s[1]) - expect) < 0.15 and abs(s[0]) < 0.1,
      f"measured {s.round(2)} px, expected |x| = {expect:.2f} px (434 Hz / {bw:.0f} Hz per pixel)")

# 4. motion: a 1.08 mm (0.54 px) shift is measured as such (no snapping to whole pixels)
cfg_m = copy.deepcopy(cfg)
cfg_m["scan"].update(motion=True, motion_amp_mm=1.08, breathing_period_s=4.0)
scm = FineScanner(cfg_m, ph, seq, meta, zero_field)
scm.lines_per_seg = ny                         # whole image at one instant: t = 1 s -> +1.08 mm
moved = kspace_to_image(scm.acquire(1.0, t37))
s = estimate_shifts(np.stack([base, moved]), ph["valid"])[1]
check("sub-pixel motion", abs(s[0] + 0.54) < 0.08, f"measured {s[0]:+.3f} px, expected -0.540 (shift that undoes +0.54)")

# 5. same object twice -> identical data (deterministic)
again = kspace_to_image(sc.acquire(0.0, t37))
check("repeatable", np.allclose(again, base), "two acquisitions of the same state agree")

print(f"\n{sum(results)}/{len(results)} passed")
raise SystemExit(0 if all(results) else 1)
