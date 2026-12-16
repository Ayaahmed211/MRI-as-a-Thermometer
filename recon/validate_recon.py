"""Checks of the Member 4 building blocks on small synthetic images with a known answer.

Run:  python -m recon.validate_recon
"""
import numpy as np
from scipy import ndimage

from recon.thermometry import (choose_baselines, correct_drift, estimate_shifts, phase_difference,
                               phase_to_temperature, referenceless_phase, robust_lstsq,
                               to_baseline_position)

rng = np.random.default_rng(1)
NY, NX = 80, 70
R, C = np.indices((NY, NX))
FOCUS = (40, 35)
PIX = 2.0
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def head(shift_px=0.0):
    """Ellipse with some structure, shifted along y by shift_px."""
    m = (((R - 40 - shift_px) / 34) ** 2 + ((C - 35) / 28) ** 2) < 1
    tex = 1 + 0.3 * np.sin((R - shift_px) / 3.0) * np.cos(C / 4.0)
    return ndimage.gaussian_filter(m * tex, 0.7)


# 1. phase -> temperature (paper Eq. 16): 1 degC at 3 T, TE 20 ms
dphi_1 = 2 * np.pi * 42.58e6 * (-0.01e-6) * 3.0 * 0.020
check("Eq. 16 scale", abs(phase_to_temperature(dphi_1, 0.020, 3.0) - 1.0) < 1e-12,
      f"1 degC = {dphi_1:.4f} rad")

# 2. temporal unwrapping follows a phase that goes past pi
heat = np.linspace(0, 4.5, 30)                          # rad, more than pi
imgs = np.exp(1j * heat)[:, None, None] * np.ones((30, 4, 4))
u = phase_difference(imgs, np.ones((4, 4), bool), "temporal")
check("temporal unwrapping", np.allclose(u[:, 0, 0], heat), f"last value {u[-1, 0, 0]:.3f} rad (true 4.500)")

# 3. robust fit ignores outliers
A = np.column_stack([np.ones(200), np.arange(200)])
b = 0.5 + 0.01 * np.arange(200)
b[::10] += 6.0                                          # 10% outliers
coef = robust_lstsq(A, b)
check("robust plane fit", np.allclose(coef, [0.5, 0.01], atol=1e-6), f"coef {coef.round(4)} (true [0.5 0.01])")

# 4. drift plane removed
mask = head() > 0.3
ref = mask & (np.hypot(R - FOCUS[0], C - FOCUS[1]) * PIX > 25)
plane = 0.3 + 0.01 * R - 0.02 * C
d, _ = correct_drift(plane[None] * np.ones((2, 1, 1)), ref, "plane")
check("drift plane", np.abs(d[:, mask]).max() < 1e-9, f"max residual {np.abs(d[:, mask]).max():.1e} rad")

# 5. referenceless: smooth background (quadratic) + Gaussian heating; no baseline used
bg = 1.0 + 0.04 * (R - 40) - 0.03 * (C - 35) + 0.0015 * (R - 40) ** 2
hot = 4.0 * np.exp(-((R - FOCUS[0]) ** 2 + (C - FOCUS[1]) ** 2) / (2 * 2.0 ** 2))
img = head() * np.exp(1j * (bg + hot))
est, disk, ring = referenceless_phase(img[None], mask, FOCUS, PIX, 20, 34, order=2)
err = np.abs(est[0][disk] - hot[disk])
check("referenceless", err.max() < 0.02, f"max error {err.max():.4f} rad inside the {disk.sum()}-px disk")

# 6. multi-baseline picks the library image at the same position
shifts = [-2, -1, 0, 1, 2]
library = np.stack([head(s) * np.exp(1j * 0.1 * R) for s in shifts])
frames = np.stack([head(1) * np.exp(1j * 0.1 * R), head(-2) * np.exp(1j * 0.1 * R)])
pick = choose_baselines(frames, library, mask)
check("multi-baseline choice", list(pick) == [3, 0], f"picked shifts {[shifts[p] for p in pick]} (true [1, -2])")

# 7. registration finds the shift and moves the map back
moving = np.stack([head(0), head(1.5)])
s = estimate_shifts(moving, mask)
check("shift estimate", abs(s[1, 0] + 1.5) < 0.1 and abs(s[1, 1]) < 0.1, f"{s[1].round(2)} px (true [-1.5, 0])")
blob = np.exp(-((R - 40) ** 2 + (C - 35) ** 2) / (2 * 4.0 ** 2))
moved = ndimage.shift(blob, (1.5, 0), order=3)
back = to_baseline_position(np.stack([blob, moved]), np.array([[0, 0], [-1.5, 0]]), order=3)
check("map moved back", np.nanmax(np.abs(back[1] - blob)) < 0.02, f"max diff {np.nanmax(np.abs(back[1] - blob)):.3f} (peak 1)")

print(f"\n{sum(results)}/{len(results)} passed")
raise SystemExit(0 if all(results) else 1)
