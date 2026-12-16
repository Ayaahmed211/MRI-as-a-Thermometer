"""Block 4 (Member 4): image reconstruction and PRF-shift thermometry.

Input : results/<name>/kspace.h5 (written by stage 3; k-space is centered, see mri/kspace.py)
Output: results/<name>/temp_est.npy, dT_est.npy, cem43_est.npy, ablation_est.npy,
        recon_mask.npy, recon_preview.png

Steps and where they come from
------------------------------
1. Reconstruction: centered 2D inverse DFT of every frame (Nishimura 5.7.3).
2. Mask: keep pixels whose baseline magnitude is well above the noise (noise measured
   in the image corners, which contain no tissue), and drop fat. Fat has (almost) no
   PRF shift (Rieke & Butts Pauly 2008, p. 9-10); clinically fat is located with fat
   suppression or a fat/water (Dixon) scan, here we take the fat map of the phantom.
3. Phase difference to the baseline (frame 0): dphi_k = arg(S_k * conj(S_0)). Using the
   complex product removes everything that is the same in both images: B0 inhomogeneity,
   the receive-coil phase, the fat chemical shift (paper Eq. 16 and p. 8).
4. Phase unwrapping. arg() only returns values in [-pi, pi]; at 3 T and TE = 20 ms that is
   only +-19.6 degC, but the tumor heats by ~28 degC. Methods (compared in the report):
     "temporal": add up the frame-to-frame phase changes. Correct as long as the phase
                 changes by less than pi between two frames (here at most 0.5 rad).
                 Not with motion: a pixel then holds different tissue in different
                 frames, and those jumps are added up as false 2*pi steps.
     "spatial" : 2D unwrapping of each frame (scikit-image, Herraez et al. 2002), then the
                 2*pi offset is fixed with the unheated reference region.
     "none"    : no unwrapping (shows the failure).
5. Drift correction (paper p. 11): a drift of the main field adds the same phase to every
   pixel and looks like heating or cooling. It is estimated in a reference region far from
   the heating focus (the focus position is known from the treatment plan) and removed:
     "none", "mean" (uniform drift: median of the reference region),
     "plane" (fit a + b*x + c*y in the reference region; paper: "fitting a linear plane").
6. Temperature: dT = dphi / (2*pi * gamma_bar * alpha * B0 * TE), alpha = -0.01 ppm/degC
   (paper Eq. 16; gamma_bar = 42.58 MHz/T, so 2*pi*gamma_bar = gamma).
Motion (paper p. 13-15). Baseline subtraction assumes the tissue has not moved; when it
has, a pixel is compared with a baseline of different tissue (Fig. 6 of the paper). The
`recon: motion:` setting chooses the fix:
     "none"         : single baseline (frame 0).
     "multibaseline": a library of baselines is acquired before heating at different
                      positions; every frame uses the library image whose magnitude matches
                      it best (paper p. 14). Needs scan: baseline_library_frames > 0.
     "referenceless": no baseline at all. In each frame the background phase is fitted with
                      a smooth polynomial on a ring of unheated tissue around the planned
                      focus and extrapolated inside it; heating = phase minus the fit
                      (paper p. 15). Only gives temperature inside the ring (NaN outside).
   After that, `register: true` moves each temperature map back to the baseline position
   (shift found by cross-correlating the magnitude images), so the dose of a piece of tissue
   is accumulated in that tissue even when it moves.
7. Thermal dose CEM43 with the same function as the ground truth (heat/dose.py) and the
   ablation zone where CEM43 >= 240 min (paper p. 2, Sapareto & Dewey 1984).
"""

from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

from heat.dose import cem43
from mri.kspace import kspace_to_image

GAMMA_BAR = 42.58e6          # Hz/T


# ----------------------------------------------------------------------------- loading
def load_acquisition(out):
    """Read kspace.h5 and reconstruct the complex images of all frames."""
    with h5py.File(Path(out) / "kspace.h5", "r") as f:
        kspace = f["kspace"][:]
        acq = {
            "t": f["t"][:].astype(float),
            "TE": float(f["TE"][()]),
            "B0": float(f["B0"][()]),
            "simulator": str(f.attrs.get("simulator", "")),
        }
        if "library_kspace" in f:
            acq["library"] = kspace_to_image(f["library_kspace"][:])
            acq["library_t"] = f["library_t"][:].astype(float)
    images = kspace_to_image(kspace)
    return images, acq


# ----------------------------------------------------------------------------- masks
def noise_sigma(image, corner=8):
    """Noise standard deviation from the four image corners (no tissue there)."""
    c = corner
    patches = [image[:c, :c], image[:c, -c:], image[-c:, :c], image[-c:, -c:]]
    vals = np.concatenate([p.ravel() for p in patches])
    # real and imaginary parts each carry noise of std sigma
    return float(np.std(np.concatenate([vals.real, vals.imag])))


def tissue_mask(baseline, fat_mask=None, n_sigma=8.0, min_size=20, fat_margin_px=0):
    """Pixels with reliable phase: baseline magnitude above n_sigma noise, no fat.

    The phase noise of a pixel is about sigma / |S| (paper Eq. 18), so a pixel with
    |S| = 8 sigma has a phase noise of ~0.13 rad (~0.8 degC at 3 T, TE = 20 ms).
    """
    sigma = noise_sigma(baseline)
    mask = np.abs(baseline) > n_sigma * sigma
    mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
        mask = np.isin(lab, np.flatnonzero(sizes >= min_size) + 1)
    if fat_mask is not None:
        fat = np.asarray(fat_mask, bool)
        if fat_margin_px > 0:
            # with motion, pixels next to fat get a changing fraction of fat, whose
            # -3.4 ppm shift is far larger than any PRF change -> not usable
            fat = ndimage.binary_dilation(fat, iterations=int(fat_margin_px))
        mask &= ~fat
    return mask, sigma


def reference_mask(mask, focus_idx, pixel_size_mm, margin_mm):
    """Tissue pixels farther than margin_mm from the planned heating focus."""
    rows, cols = np.indices(mask.shape)
    dist = np.hypot(rows - focus_idx[0], cols - focus_idx[1]) * pixel_size_mm
    return mask & (dist > margin_mm)


# ----------------------------------------------------------------------------- phase
def phase_difference(images, mask, method="temporal", ref_mask=None, baselines=None):
    """Phase of every frame relative to its baseline, unwrapped with `method`.

    baselines: one baseline image per frame (multi-baseline); default frame 0 for all.
    """
    base = images[:1] if baselines is None else baselines
    wrapped = np.angle(images * np.conj(base))
    if method == "none":
        return wrapped

    if method == "temporal":
        # add up the frame-to-frame changes (each must be < pi); same as summing
        # arg(S_k S_k-1*) when the baseline is fixed
        return np.unwrap(wrapped, axis=0)

    if method == "spatial":
        from skimage.restoration import unwrap_phase
        out = np.zeros_like(wrapped)
        for k in range(wrapped.shape[0]):
            u = unwrap_phase(np.ma.array(wrapped[k], mask=~mask)).filled(0.0)
            if ref_mask is not None and ref_mask.any():
                # unwrapping is only defined up to 2*pi*n: the unheated region must be ~0
                u -= 2 * np.pi * np.round(np.median(u[ref_mask]) / (2 * np.pi))
            out[k] = u
        return out

    raise ValueError(f"unknown unwrap method {method!r}")


def choose_baselines(images, library, region):
    """Multi-baseline: for every frame, the index of the library image whose magnitude
    (normalized, compared only in `region`) is closest. Heated tissue is left out of
    `region` because heating can change the magnitude too."""
    def norm(m):
        m = np.abs(m)[:, region]
        return m / np.linalg.norm(m, axis=1, keepdims=True)
    f, lib = norm(images), norm(library)
    cost = ((f[:, None, :] - lib[None, :, :]) ** 2).sum(-1)       # frames x library
    return np.argmin(cost, axis=1)


def poly_terms(rows, cols, order, center, scale):
    """2D polynomial terms x^i y^j, i + j <= order (coordinates scaled to about -1..1)."""
    y = (rows - center[0]) / scale
    x = (cols - center[1]) / scale
    return np.column_stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)])


def referenceless_phase(images, mask, focus, pixel_size_mm, r_in_mm=20.0, r_out_mm=34.0, order=2):
    """Referenceless thermometry (paper p. 15): heating phase of every frame without a
    baseline. The background phase (B0, coil, drift) is smooth, so a polynomial fitted on
    a ring of unheated tissue (r_in..r_out from the planned focus) predicts it inside.
    Returns dphi (NaN outside the disk r <= r_out) and the disk."""
    from skimage.restoration import unwrap_phase
    rows, cols = np.indices(mask.shape)
    dist = np.hypot(rows - focus[0], cols - focus[1]) * pixel_size_mm
    disk = mask & (dist <= r_out_mm)
    lab, _ = ndimage.label(disk)              # keep the tissue piece that contains the focus
    disk = lab == lab[focus]
    ring = disk & (dist >= r_in_mm)
    scale = r_out_mm / pixel_size_mm
    A_ring = poly_terms(rows[ring], cols[ring], order, focus, scale)
    A_disk = poly_terms(rows[disk], cols[disk], order, focus, scale)
    out = np.full(images.shape, np.nan)
    for k in range(images.shape[0]):
        u = unwrap_phase(np.ma.array(np.angle(images[k]), mask=~disk)).filled(0.0)
        coef = robust_lstsq(A_ring, u[ring])
        out[k][disk] = u[disk] - A_disk @ coef
    return out, disk, ring


def estimate_shifts(images, region):
    """Rigid in-plane shift (pixels) of every frame relative to frame 0, from the
    cross-correlation of the magnitude images (scikit-image phase_cross_correlation)."""
    from skimage.registration import phase_cross_correlation
    ref = np.where(region, np.abs(images[0]), 0.0)
    shifts = np.zeros((images.shape[0], 2))
    for k in range(1, images.shape[0]):
        mov = np.abs(images[k])
        shifts[k] = phase_cross_correlation(ref, mov, upsample_factor=20, normalization=None)[0]
    return shifts


def to_baseline_position(dT, shifts, min_shift_px=0.1, order=1):
    """Move each temperature map by its shift so every pixel follows the same tissue.
    NaN (unknown) pixels are kept out of the interpolation."""
    out = dT.copy()
    for k, s in enumerate(shifts):
        if np.hypot(*s) < min_shift_px:
            continue
        known = np.isfinite(dT[k])
        w = ndimage.shift(known.astype(float), s, order=1, mode="constant")
        v = ndimage.shift(np.where(known, dT[k], 0.0), s, order=order, mode="constant")
        out[k] = np.where(w > 0.5, v / np.maximum(w, 1e-6), np.nan)
    return out


def robust_lstsq(A, b, n_iter=3, n_mad=3.0):
    """Least squares that ignores outliers (e.g. edge pixels where other tissue moved in):
    fit, drop points farther than n_mad robust standard deviations, fit again."""
    keep = np.isfinite(b)
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        r = b - A @ coef
        med = np.median(r[keep])           # outliers also shift the fit, so center first
        mad = 1.4826 * np.median(np.abs(r[keep] - med))
        new = np.isfinite(b) & (np.abs(r - med) <= n_mad * max(mad, 1e-12))
        if new.sum() < A.shape[1] * 3 or np.array_equal(new, keep):
            return coef
        keep = new
    coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
    return coef


def consistent_pixels(images, baselines, tol):
    """Per frame: pixels whose magnitude agrees with their baseline within `tol`
    (relative). A big change means different tissue has moved into the pixel, so its
    phase difference is not temperature."""
    b = np.abs(baselines)
    return np.abs(np.abs(images) - b) <= tol * np.maximum(b, 1e-12)


def correct_drift(dphi, ref_mask, method="plane"):
    """Remove the phase of unheated tissue (field drift) estimated in ref_mask."""
    if method == "none" or not ref_mask.any():
        return dphi, np.zeros(dphi.shape[0])
    out = dphi.copy()
    removed = np.zeros(dphi.shape[0])
    rows, cols = np.nonzero(ref_mask)
    if method == "mean":
        for k in range(dphi.shape[0]):
            b = np.median(dphi[k][ref_mask])
            out[k] -= b
            removed[k] = b
        return out, removed
    if method == "plane":
        A = np.column_stack([np.ones(rows.size), rows, cols]).astype(float)
        R, C = np.indices(dphi.shape[1:])
        for k in range(dphi.shape[0]):
            coef = robust_lstsq(A, dphi[k][ref_mask])
            plane = coef[0] + coef[1] * R + coef[2] * C
            out[k] -= plane
            removed[k] = coef[0] + coef[1] * rows.mean() + coef[2] * cols.mean()
        return out, removed
    raise ValueError(f"unknown drift method {method!r}")


def phase_to_temperature(dphi, TE, B0, alpha_ppm=-0.01):
    """Paper Eq. 16: dT = dphi / (gamma * alpha * B0 * TE)."""
    return dphi / (2 * np.pi * GAMMA_BAR * alpha_ppm * 1e-6 * B0 * TE)


# ----------------------------------------------------------------------------- stage 4
def run_recon(cfg, out, make_figure=True):
    out = Path(out)
    rc = cfg.get("recon", {})
    unwrap = rc.get("unwrap", "temporal")
    drift = rc.get("drift", "plane")
    alpha = float(rc.get("alpha_ppm", -0.01))
    n_sigma = float(rc.get("mask_n_sigma", 8.0))
    margin_mm = float(rc.get("ref_margin_mm", 25.0))
    threshold = float(rc.get("ablation_cem43_min", 240.0))
    motion = rc.get("motion", "none")
    mag_tol = rc.get("magnitude_tolerance", None)
    register = bool(rc.get("register", True))

    ph = np.load(cfg["phantom"])
    focus = tuple(int(v) for v in ph["tumor_center_idx"])     # planned focus (treatment plan)
    pix_mm = float(ph["pixel_size_m"]) * 1000.0
    fat = ph["fat_mask"] if "fat_mask" in ph else None

    images, acq = load_acquisition(out)
    fat_margin_px = int(round(float(rc.get("fat_margin_mm", 0.0)) / pix_mm))
    mask, sigma = tissue_mask(images[0], fat, n_sigma=n_sigma, fat_margin_px=fat_margin_px)
    ref = reference_mask(mask, focus, pix_mm, margin_mm)

    motion_note = ""
    if motion == "referenceless":
        r_in = float(rc.get("referenceless_inner_mm", 20.0))
        r_out = float(rc.get("referenceless_outer_mm", 34.0))
        order = int(rc.get("referenceless_order", 2))
        dphi, disk, ring = referenceless_phase(images, mask, focus, pix_mm, r_in, r_out, order)
        drift, drift_rad, ref = "none (inside the fit)", np.zeros(len(images)), ring
        motion_note = (f"referenceless: order-{order} polynomial on a {r_in:.0f}-{r_out:.0f} mm ring "
                       f"({int(ring.sum())} px), temperature only inside {r_out:.0f} mm ({int(disk.sum())} px)")
    else:
        baselines = None
        if motion == "multibaseline":
            if "library" not in acq:
                raise ValueError("motion: multibaseline needs scan: baseline_library_frames > 0 in stage 3")
            library = np.concatenate([images[:1], acq["library"]])
            pick = choose_baselines(images, library, ref)
            baselines = library[pick]
            motion_note = (f"multi-baseline: library of {len(library)} images; "
                           f"{len(np.unique(pick))} different ones used")
        elif motion != "none":
            raise ValueError(f"unknown motion method {motion!r}")
        dphi = phase_difference(images, mask, unwrap, ref_mask=ref, baselines=baselines)
        dphi, drift_rad = correct_drift(dphi, ref, drift)
        if mag_tol is not None:
            ok = consistent_pixels(images, images[:1] if baselines is None else baselines, float(mag_tol))
            dphi = np.where(ok, dphi, np.nan)
            motion_note += (f"{' | ' if motion_note else ''}magnitude check: "
                            f"{100 * (1 - ok[:, mask].mean()):.2f}% of pixel-frames rejected")
    dT = phase_to_temperature(dphi, acq["TE"], acq["B0"], alpha)
    dT = np.where(mask[None], dT, np.nan)

    shifts = np.zeros((len(images), 2))
    if register:
        shifts = estimate_shifts(images, mask)
        dT = to_baseline_position(dT, shifts)
        dT = np.where(mask[None], dT, np.nan)
        moved = np.hypot(*shifts.T) >= 0.1
        motion_note += (f"{' | ' if motion_note else ''}registration: {int(moved.sum())} frames moved back "
                        f"(largest shift {np.abs(shifts).max() * pix_mm:.1f} mm)")

    # Outside the mask the temperature is unknown; for the dose we treat it as 37 degC.
    temp_est = 37.0 + np.nan_to_num(dT, nan=0.0)
    dose = cem43(temp_est, acq["t"])
    abl = (dose >= threshold) & mask

    np.save(out / "dT_est.npy", dT)
    np.save(out / "temp_est.npy", temp_est)
    np.save(out / "cem43_est.npy", dose)
    np.save(out / "ablation_est.npy", abl)
    np.save(out / "recon_mask.npy", mask)

    print(f"  data from: {acq['simulator']}")
    print(f"  motion = {motion} | unwrap = {unwrap} | drift = {drift} | alpha = {alpha} ppm/degC | "
          f"TE = {acq['TE']*1e3:.1f} ms | B0 = {acq['B0']:.1f} T")
    print(f"  mask: {int(mask.sum())} pixels (noise sigma {sigma:.2e}, threshold {n_sigma:.0f} sigma); "
          f"reference region: {int(ref.sum())} pixels")
    if motion_note:
        print("  " + motion_note)
    # Hottest frame judged near the planned focus (median within 4 mm), not by the
    # single hottest pixel anywhere: with motion, edge artifacts can be "hotter".
    near = mask & (np.hypot(*(np.indices(mask.shape) - np.array(focus)[:, None, None])) * pix_mm <= 4.0)
    k_hot = int(np.argmax(np.nanmedian(dT[:, near], axis=1)))
    print(f"  hottest frame near the focus t = {acq['t'][k_hot]:.0f} s: max dT there = {np.nanmax(dT[k_hot][near]):.1f} degC | "
          f"drift removed at the end: {phase_to_temperature(drift_rad[-1], acq['TE'], acq['B0'], alpha):+.2f} degC")
    print(f"  estimated ablation (CEM43 >= {threshold:.0f} min): {int(abl.sum())} pixels")
    print("  saved temp_est.npy, dT_est.npy, cem43_est.npy, ablation_est.npy, recon_mask.npy")

    if make_figure:
        drift_degC = phase_to_temperature(drift_rad, acq["TE"], acq["B0"], alpha)
        preview(out, images, dT, mask, ref, abl, acq, ph, k_hot, drift_degC, motion)
    return temp_est, abl


def preview(out, images, dT, mask, ref, abl, acq, ph, k_hot, drift_degC, motion="none"):
    """Quality-control figure. Truth is shown only to check the result by eye;
    the numbers for the report come from stage 5."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T_true = np.load(Path(out) / "temp_true.npy")
    abl_true = np.load(Path(out) / "ablation_true.npy")
    t = acq["t"]
    ci, cj = (int(v) for v in ph["tumor_center_idx"])
    tumor = ph["tumor_mask"]
    h = 14
    r0, r1 = max(ci - h, 0), min(ci + h + 1, mask.shape[0])
    c0, c1 = max(cj - h, 0), min(cj + h + 1, mask.shape[1])
    ext = [c0 - 0.5, c1 - 0.5, r0 - 0.5, r1 - 0.5]
    crop = (slice(r0, r1), slice(c0, c1))
    vmax = max(float(np.nanmax(T_true - 37)), 1.0)

    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    a = ax[0, 0]
    a.imshow(np.abs(images[0]), origin="lower", cmap="gray")
    over = np.where(mask & (dT[k_hot] > 2), dT[k_hot], np.nan)
    im = a.imshow(over, origin="lower", cmap="hot", vmin=0, vmax=vmax, alpha=0.9)
    a.contour(ref, levels=[0.5], colors="c", linewidths=0.6)
    a.set_title(f"MR temperature rise on the image, t = {t[k_hot]:.0f} s\n"
                + ("(cyan: polynomial-fit ring)" if motion == "referenceless" else "(cyan: drift reference region)"))
    plt.colorbar(im, ax=a, fraction=0.046, label="dT (degC)")

    for a, data, title in [(ax[0, 1], dT[k_hot][crop], "MR thermometry dT (zoom)"),
                           (ax[0, 2], np.where(mask, T_true[k_hot] - 37, np.nan)[crop], "true dT (check only)")]:
        im = a.imshow(data, origin="lower", cmap="hot", vmin=0, vmax=vmax, extent=ext)
        a.contour(np.arange(c0, c1), np.arange(r0, r1), tumor[crop], levels=[0.5], colors="c", linewidths=1)
        a.set_title(f"{title}, t = {t[k_hot]:.0f} s")
        plt.colorbar(im, ax=a, fraction=0.046, label="degC")

    a = ax[1, 0]
    err = (dT[k_hot] - (T_true[k_hot] - 37))[crop]
    im = a.imshow(err, origin="lower", cmap="coolwarm", vmin=-3, vmax=3, extent=ext)
    a.set_title("error = MR - true (degC), zoom")
    plt.colorbar(im, ax=a, fraction=0.046)

    a = ax[1, 1]
    a.plot(t, T_true[:, ci, cj], "r-", lw=2, label="true, tumor center")
    a.plot(t, 37 + dT[:, ci, cj], "bo--", ms=3, label="MR thermometry, tumor center")
    a.plot(t, 37 + drift_degC, "g-", label="37 + drift removed (reference region)")
    a.axhline(43, color="gray", lw=0.8, ls=":")
    a.set_xlabel("time (s)")
    a.set_ylabel("temperature (degC)")
    a.legend(fontsize=8)
    a.set_title("time curves")

    a = ax[1, 2]
    a.imshow(np.abs(images[0])[crop], origin="lower", cmap="gray", extent=ext)
    a.contour(np.arange(c0, c1), np.arange(r0, r1), tumor[crop], levels=[0.5], colors="y", linewidths=1.5)
    a.contour(np.arange(c0, c1), np.arange(r0, r1), abl_true[crop], levels=[0.5], colors="lime", linewidths=1.5)
    a.contour(np.arange(c0, c1), np.arange(r0, r1), abl[crop], levels=[0.5], colors="m", linewidths=1.5, linestyles="--")
    a.set_title("ablation zone (CEM43 >= 240 min)\ntumor: yellow | true: green | MR estimate: magenta dashed")

    fig.suptitle(f"motion correction: {motion}", fontsize=11)
    plt.tight_layout()
    plt.savefig(Path(out) / "recon_preview.png", dpi=110)
    plt.close(fig)
    print("  saved recon_preview.png")
