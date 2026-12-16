"""Block 5 (Member 5): evaluation of the MR thermometry against the true temperature.

Input : results/<name>/ temp_true.npy, t.npy, ablation_true.npy (stage 2),
        dT_est.npy, ablation_est.npy, recon_mask.npy (stage 4), mri_images.npy (stage 3)
Output: results/<name>/ metrics.json, eval_error_maps.png, eval_animation.gif

Metrics (proposal section 6):
- Accuracy : RMSE of the temperature (MR - true) inside the tumor and in a 5 mm ring around it,
             over all frames; target about 1 degC. Also the error of the peak tumor temperature.
- Precision: standard deviation of the MR temperature in unheated tissue (true change ~0),
             over all pixels and frames, and its mean (bias, e.g. from drift). Also on unheated
             white matter only (a fixed tissue, so it can be compared with Eq. 18).
- Ablation : Dice overlap of the MR and true ablation zones (CEM43 >= 240 min), plus the
             pixel counts that matter clinically: false ablation (healthy tissue called
             destroyed) and missed (destroyed tissue not seen), and how much of the tumor is
             covered in each. Dice is not defined when both zones are empty (reported as None),
             and it is insensitive: it stays 1.00 even with a 13 degC error (see README).
Pixels the recon did not measure (NaN in dT_est, e.g. outside the referenceless disk) are
left out of the temperature metrics; the number of measured pixels is reported. Frame 0 is
the baseline (error 0 by construction) and is left out too.
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

RING_MM = 5.0          # "around the tumor": up to 5 mm outside its edge
HEATED_DEGC = 0.5      # tissue whose true rise stays below this (with a margin) is "unheated"


def regions(ph, T_true, mask):
    """Tumor, ring around it and unheated tissue (all inside the recon mask)."""
    pix_mm = float(ph["pixel_size_m"]) * 1000
    tumor = ph["tumor_mask"].astype(bool)
    dist_out = ndimage.distance_transform_edt(~tumor) * pix_mm
    ring = (dist_out > 0) & (dist_out <= RING_MM)
    rise = T_true.max(0) - 37.0
    unheated = ~ndimage.binary_dilation(rise > HEATED_DEGC, iterations=3)
    return tumor & mask, ring & mask, unheated & mask


def compute_metrics(out, ph):
    out = Path(out)
    T = np.load(out / "temp_true.npy")
    t = np.load(out / "t.npy")
    dT = np.load(out / "dT_est.npy")
    mask = np.load(out / "recon_mask.npy")
    abl_t = np.load(out / "ablation_true.npy").astype(bool)
    abl_e = np.load(out / "ablation_est.npy").astype(bool)
    err = dT - (T - 37.0)
    tumor, ring, unheated = regions(ph, T, mask)

    e_all = err[1:]          # frame 0 is the baseline itself (error 0 by construction)

    def rmse(region):
        e = e_all[:, region]
        return float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else None

    eu = e_all[:, unheated]
    eu = eu[np.isfinite(eu)]
    # same, on one fixed tissue: unheated white matter away from its edges. The recon mask drops
    # weak pixels when the noise is high, which changes the pixel mix of "unheated"; this one does
    # not change, so it follows Eq. 18 (noise ~ 1 / SNR) directly.
    valid, lab = ph["valid"].astype(bool), ph["label"]
    wm = lab == np.bincount(lab[valid][lab[valid] >= 0]).argmax()
    wm = ndimage.binary_erosion(wm & valid & ~ph["fat_mask"].astype(bool)) & unheated
    ew = e_all[:, wm]
    ew = ew[np.isfinite(ew)]
    # peak: hottest frame of the true tumor mean, compared with the MR tumor mean at that frame
    true_mean = (T[:, tumor] - 37.0).mean(1)
    k = int(np.argmax(true_mean))
    mr_mean = float(np.nanmean(dT[k, tumor])) if np.isfinite(dT[k, tumor]).any() else None

    both = abl_t.sum() + abl_e.sum()
    tum = ph["tumor_mask"].astype(bool)
    m = {
        "rmse_tumor_degC": rmse(tumor),
        "rmse_around_tumor_degC": rmse(ring),
        "meets_1degC_target": (rmse(tumor) is not None and rmse(tumor) <= 1.0),
        "peak_tumor_mean_true_degC": float(37 + true_mean[k]),
        "peak_tumor_mean_mr_degC": None if mr_mean is None else float(37 + mr_mean),
        "peak_time_s": float(t[k]),
        "precision_unheated_degC": float(eu.std()) if eu.size else None,
        "bias_unheated_degC": float(eu.mean()) if eu.size else None,
        "precision_wm_degC": float(ew.std()) if ew.size else None,
        "dice": None if both == 0 else float(2 * (abl_t & abl_e).sum() / both),
        "ablation_true_px": int(abl_t.sum()),
        "ablation_mr_px": int(abl_e.sum()),
        "false_ablation_px": int((abl_e & ~abl_t).sum()),
        "missed_ablation_px": int((abl_t & ~abl_e).sum()),
        "tumor_ablated_true_pct": float(100 * (abl_t & tum).sum() / tum.sum()),
        "tumor_ablated_mr_pct": float(100 * (abl_e & tum).sum() / tum.sum()),
        "measured_px": int(np.isfinite(dT[-1]).sum()),
        "mask_px": int(mask.sum()),
    }
    return m, err, (tumor, ring, unheated)


# ----------------------------------------------------------------------------- figures
def error_figure(out, err, regs, ph, t, metrics, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tumor, ring, unheated = regs
    T = np.load(Path(out) / "temp_true.npy")
    mag = np.abs(np.load(Path(out) / "mri_images.npy")[0])
    ci, cj = (int(v) for v in ph["tumor_center_idx"])
    k_peak = int(np.argmax(T[:, ci, cj]))
    times = [k_peak // 2, k_peak, min(k_peak + (len(t) - k_peak) // 2, len(t) - 1), len(t) - 1]

    fig, ax = plt.subplots(2, 4, figsize=(19, 9))
    for a, k in zip(ax[0], times):
        a.imshow(mag, origin="lower", cmap="gray")
        im = a.imshow(err[k], origin="lower", cmap="coolwarm", vmin=-3, vmax=3, alpha=0.85)
        a.contour(ph["tumor_mask"], [0.5], colors="k", linewidths=0.8)
        a.set_title(f"error MR - true, t = {t[k]:.0f} s")
        a.set_xticks([]); a.set_yticks([])
    plt.colorbar(im, ax=ax[0, -1], fraction=0.046, label="degC")

    rms_px = np.sqrt(np.nanmean(err ** 2, axis=0))
    a = ax[1, 0]
    a.imshow(mag, origin="lower", cmap="gray")
    im = a.imshow(rms_px, origin="lower", cmap="magma", vmin=0, vmax=2, alpha=0.9)
    a.contour(ph["tumor_mask"], [0.5], colors="c", linewidths=0.8)
    a.set_title("RMS error over time, per pixel")
    a.set_xticks([]); a.set_yticks([])
    plt.colorbar(im, ax=a, fraction=0.046, label="degC")

    a = ax[1, 1]
    for reg, lab in ((tumor, "tumor"), (ring, f"ring {RING_MM:.0f} mm around"), (unheated, "unheated tissue")):
        e = err[:, reg]
        a.plot(t, np.sqrt(np.nanmean(e ** 2, axis=1)), label=lab)
    a.axhline(1.0, color="gray", ls=":", label="1 degC target")
    a.set_xlabel("time (s)"); a.set_ylabel("RMS error (degC)"); a.set_ylim(bottom=0)
    a.legend(fontsize=8); a.set_title("error over time")

    a = ax[1, 2]
    a.plot(t, (T[:, tumor] - 37).mean(1) + 37, "r-", lw=2, label="true, tumor mean")
    a.plot(t, np.nanmean(err[:, tumor] + T[:, tumor] - 37, axis=1) + 37, "bo--", ms=3, label="MR, tumor mean")
    a.axhline(43, color="gray", lw=0.8, ls=":")
    a.set_xlabel("time (s)"); a.set_ylabel("degC"); a.legend(fontsize=8); a.set_title("tumor temperature")

    a = ax[1, 3]
    a.axis("off")
    f = lambda v, fmt: "n/a" if v is None else format(v, fmt)
    txt = (f"{name}\n\n"
           f"RMSE tumor:        {f(metrics['rmse_tumor_degC'], '.2f')} degC\n"
           f"RMSE around tumor: {f(metrics['rmse_around_tumor_degC'], '.2f')} degC\n"
           f"1 degC target met: {'yes' if metrics['meets_1degC_target'] else 'no'}\n"
           f"peak (tumor mean): MR {f(metrics['peak_tumor_mean_mr_degC'], '.1f')} vs true "
           f"{metrics['peak_tumor_mean_true_degC']:.1f} degC\n\n"
           f"precision unheated: {f(metrics['precision_unheated_degC'], '.2f')} degC\n"
           f"bias unheated:      {f(metrics['bias_unheated_degC'], '+.2f')} degC\n\n"
           f"ablation: MR {metrics['ablation_mr_px']} px vs true {metrics['ablation_true_px']} px\n"
           f"  false {metrics['false_ablation_px']}, missed {metrics['missed_ablation_px']}\n"
           f"  Dice {f(metrics['dice'], '.2f')}\n"
           f"  tumor ablated: MR {metrics['tumor_ablated_mr_pct']:.0f}% vs true {metrics['tumor_ablated_true_pct']:.0f}%")
    a.text(0.0, 1.0, txt, va="top", family="monospace", fontsize=10)
    plt.tight_layout()
    plt.savefig(Path(out) / "eval_error_maps.png", dpi=90)
    plt.close(fig)


def animation(out, ph, t, name, fps=5):
    """MR image of every frame with the MR temperature rise on top, and the tumor curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    out = Path(out)
    imgs = np.abs(np.load(out / "mri_images.npy"))
    dT = np.load(out / "dT_est.npy")
    T = np.load(out / "temp_true.npy")
    abl_e = np.load(out / "ablation_est.npy")
    tumor = ph["tumor_mask"].astype(bool)
    vmax = max(float(T.max() - 37), 1.0)
    mr_curve = 37 + np.nanmean(dT[:, tumor], axis=1)
    true_curve = T[:, tumor].mean(1)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=0.02, right=0.97, wspace=0.35, bottom=0.12)
    bg = a0.imshow(imgs[0], origin="lower", cmap="gray", vmin=0, vmax=np.percentile(imgs[0], 99.5))
    ov = a0.imshow(np.full(dT.shape[1:], np.nan), origin="lower", cmap="hot", vmin=0, vmax=vmax)
    a0.contour(tumor, [0.5], colors="c", linewidths=0.8)
    a0.set_xticks([]); a0.set_yticks([])
    plt.colorbar(ov, ax=a0, fraction=0.046, label="MR rise (degC)")
    a0.set_xlabel("color: MR rise > 2 degC, cyan: tumor, green (end): MR ablation zone", fontsize=8)
    title = a0.set_title("")
    a1.plot(t, true_curve, "r-", lw=2, label="true (tumor mean)")
    line, = a1.plot([], [], "bo-", ms=3, label="MR thermometry")
    a1.axhline(43, color="gray", ls=":", lw=0.8)
    a1.set_xlim(t[0], t[-1]); a1.set_ylim(36, max(true_curve.max(), np.nanmax(mr_curve)) + 2)
    a1.set_xlabel("time (s)"); a1.set_ylabel("degC"); a1.legend(loc="upper right", fontsize=8)
    a1.set_title(name)
    dose_c = None

    def frame(k):
        nonlocal dose_c
        bg.set_data(imgs[k])
        ov.set_data(np.where(dT[k] > 2, dT[k], np.nan))
        title.set_text(f"t = {t[k]:.0f} s")
        line.set_data(t[:k + 1], mr_curve[:k + 1])
        if k == len(t) - 1 and dose_c is None:
            dose_c = a0.contour(abl_e, [0.5], colors="lime", linewidths=1.2)
        return bg, ov, line, title

    anim = FuncAnimation(fig, frame, frames=len(t), blit=False)
    anim.save(out / "eval_animation.gif", writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)


# ----------------------------------------------------------------------------- stage 5
def run_eval(cfg, out, make_figures=True):
    out = Path(out)
    ph = np.load(cfg["phantom"])
    t = np.load(out / "t.npy")
    metrics, err, regs = compute_metrics(out, ph)
    metrics["name"] = cfg["name"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    f = lambda v, fmt: "n/a" if v is None else format(v, fmt)
    print(f"  accuracy : RMSE tumor {f(metrics['rmse_tumor_degC'], '.2f')} degC, around tumor "
          f"{f(metrics['rmse_around_tumor_degC'], '.2f')} degC (target ~1: {'met' if metrics['meets_1degC_target'] else 'NOT met'})")
    print(f"  peak     : tumor mean MR {f(metrics['peak_tumor_mean_mr_degC'], '.1f')} vs true "
          f"{metrics['peak_tumor_mean_true_degC']:.1f} degC at t = {metrics['peak_time_s']:.0f} s")
    print(f"  precision: {f(metrics['precision_unheated_degC'], '.2f')} degC, bias {f(metrics['bias_unheated_degC'], '+.2f')} degC (unheated tissue)")
    print(f"  ablation : MR {metrics['ablation_mr_px']} vs true {metrics['ablation_true_px']} px "
          f"(false {metrics['false_ablation_px']}, missed {metrics['missed_ablation_px']}), Dice {f(metrics['dice'], '.2f')}")
    print("  saved metrics.json")
    if make_figures:
        error_figure(out, err, regs, ph, t, metrics, cfg["name"])
        animation(out, ph, t, cfg["name"])
        print("  saved eval_error_maps.png, eval_animation.gif")
    return metrics
