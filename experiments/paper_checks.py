"""Experiments that test statements of the paper (Rieke & Butts Pauly, JMRI 2008) with our
simulator (simulator: fine). Each prints "paper says" / "we find" and saves a figure.

Run:  python experiments/paper_checks.py [eq18] [eq19] [fat] [alpha]     (default: all)
Outputs: results/paper_checks/*.png and paper_checks.txt

eq18  : phase noise = sigma / A (Eq. 18), so temperature noise = sigma / (A * 2 pi gamma_bar alpha B0 TE)
eq19  : SNR of the phase difference ~ TE * exp(-TE / T2*) (Eq. 19) -> best TE = T2*
fat   : p. 12: pixels with a partial volume of fat give a temperature over- or
        underestimation, depending on TE
alpha : p. 9: alpha is -0.009 to -0.01 ppm/degC in tissue; what does a wrong alpha do
"""

import copy
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heat.dose import cem43                                     # noqa: E402
from mri.fine_sim import FineScanner                            # noqa: E402
from mri.gre_sequence import design_gre_sequence                # noqa: E402
from mri.kspace import image_to_kspace, kspace_to_image         # noqa: E402
from recon.thermometry import phase_to_temperature, run_recon   # noqa: E402

OUT = Path("results/paper_checks")
OUT.mkdir(parents=True, exist_ok=True)
CFG = yaml.safe_load(open("configs/baseline.yaml", encoding="utf-8"))
PH = np.load("phantom/phantom.npz")
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    return p


def scanner(te_ms=None, tr_ms=None, b0_field=True):
    cfg = copy.deepcopy(CFG)
    if te_ms is not None:
        cfg["sequence"]["TE_ms"] = te_ms
    if tr_ms is not None:
        cfg["sequence"]["TR_ms"] = tr_ms
        cfg["frame_dt_s"] = 30                     # long TR: frames may take longer than 3 s here
    cfg["scan"].update(motion=False, b0_drift_hz_per_s=0.0)
    seq, meta = design_gre_sequence(cfg, output_path=str(OUT / "tmp.seq"))
    ny, nx = meta["matrix_y"], meta["matrix_x"]
    field = np.zeros((ny, nx))
    if b0_field:
        from phantom.scan_conditions import b0_map
        field = b0_map(PH["valid"], float(PH["pixel_size_m"]), amp_hz=20.0, seed=0, masked=False)
    return FineScanner(cfg, PH, seq, meta, field), meta


def wm_sigma(img, snr):
    """Noise level the pipeline uses: mean white-matter signal of the baseline / SNR."""
    wm = (PH["label"] == 0) & PH["valid"] & ~PH["fat_mask"]
    return np.abs(img)[wm].mean() / snr


def noisy(img, sigma, rng):
    k = image_to_kspace(img)
    return kspace_to_image(k + sigma * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)))


# ----------------------------------------------------------------------------- Eq. 18
def eq18(n_rep=40):
    say("== Eq. 18: temperature noise = sigma / (A * |2 pi gamma_bar alpha B0 TE|)")
    sc, meta = scanner()
    ny, nx = meta["matrix_y"], meta["matrix_x"]
    img = kspace_to_image(sc.acquire(0.0, lambda t: np.full((ny, nx), 37.0)))
    sigma = wm_sigma(img, 50)
    rng = np.random.default_rng(1)
    base = noisy(img, sigma, rng)
    dT = np.stack([phase_to_temperature(np.angle(noisy(img, sigma, rng) * np.conj(base)), meta["TE_s"], meta["B0_T"])
                   for _ in range(n_rep)])
    A = np.abs(img)
    k = abs(phase_to_temperature(1.0, meta["TE_s"], meta["B0_T"]))          # degC per rad
    pred = k * sigma / np.maximum(A, 1e-12)                                  # one image's phase noise
    meas = dT.std(axis=0)                                                    # over repetitions (baseline fixed)
    use = PH["valid"] & (A > 8 * sigma)
    ratio = meas[use] / pred[use]
    say(f"   paper: phase noise sigma/A.  we find: measured / predicted = {np.median(ratio):.3f} "
        f"(median over {use.sum()} pixels, 10-90%: {np.percentile(ratio, 10):.2f}-{np.percentile(ratio, 90):.2f})")
    for name, lab in (("WM", 0), ("GM", 1), ("CSF", 5)):
        m = use & (PH["label"] == lab)
        say(f"   {name:3s}: signal/noise {np.median(A[m]) / sigma:5.1f} -> temperature noise {np.median(meas[m]):.2f} degC "
            f"(predicted {np.median(pred[m]):.2f})")
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(11, 4.5))
    ax[0].loglog(pred[use], meas[use], ".", ms=2, alpha=0.4)
    lim = [pred[use].min(), pred[use].max()]
    ax[0].plot(lim, lim, "r-", label="Eq. 18 (measured = predicted)")
    ax[0].set_xlabel("predicted temperature noise (degC)"); ax[0].set_ylabel("measured (degC)")
    from matplotlib.ticker import NullFormatter
    ax[0].xaxis.set_minor_formatter(NullFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].legend(); ax[0].set_title(f"Eq. 18, every pixel ({n_rep} noisy repetitions)")
    im = ax[1].imshow(np.where(use, meas, np.nan), origin="lower", cmap="magma", vmin=0, vmax=1)
    p.colorbar(im, ax=ax[1], label="degC"); ax[1].set_title("measured temperature noise (SNR 50 in WM)")
    p.tight_layout(); p.savefig(OUT / "eq18_noise_vs_signal.png", dpi=110); p.close(fig)


# ----------------------------------------------------------------------------- Eq. 19
def eq19(tes=(5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 100), tr_ms=110, n_rep=30):
    say("== Eq. 19: SNR of the phase difference ~ TE exp(-TE/T2*) -> best TE = T2*")
    say(f"   (TR fixed at {tr_ms} ms so only TE changes, as in the paper's derivation; same noise level)")
    rng = np.random.default_rng(2)
    rows, sigma = [], None
    for te in tes:
        sc, meta = scanner(te_ms=te, tr_ms=tr_ms)
        ny, nx = meta["matrix_y"], meta["matrix_x"]
        img = kspace_to_image(sc.acquire(0.0, lambda t: np.full((ny, nx), 37.0)))
        if sigma is None:
            sigma = wm_sigma(img, 50)                  # same scanner noise for every TE
        base = noisy(img, sigma, rng)
        dT = np.stack([phase_to_temperature(np.angle(noisy(img, sigma, rng) * np.conj(base)), meta["TE_s"], meta["B0_T"])
                       for _ in range(n_rep)])
        std = dT.std(axis=0)
        row = [te]
        for lab in (0, 1):
            m = PH["valid"] & (PH["label"] == lab) & ~PH["fat_mask"]
            row.append(np.median(std[m]))
        rows.append(row)
        say(f"   TE {te:3d} ms: temperature noise WM {row[1]:.3f}, GM {row[2]:.3f} degC")
    rows = np.array(rows)
    te_f = np.linspace(rows[0, 0], rows[-1, 0], 400)
    p = plt()
    fig, ax = p.subplots(figsize=(7, 4.5))
    for i, (name, t2s) in enumerate((("WM", 53), ("GM", 66)), start=1):
        # parabola through the 3 points around the minimum -> optimum between the TE samples
        j = int(np.clip(np.argmin(rows[:, i]), 1, len(rows) - 2))
        c = np.polyfit(rows[j - 1:j + 2, 0], rows[j - 1:j + 2, i], 2)
        best = -c[1] / (2 * c[0])
        theory = 1 / (te_f * np.exp(-te_f / t2s))                        # noise ~ 1 / SNR (Eq. 19)
        theory *= rows[:, i].min() / theory.min()
        ax.plot(rows[:, 0], rows[:, i], "o", label=f"{name} simulated (best TE ~{best:.0f} ms)")
        ax.plot(te_f, theory, "-", color=ax.lines[-1].get_color(), alpha=0.6, label=f"{name} Eq. 19, T2* = {t2s} ms")
        say(f"   paper: best TE = T2* = {t2s} ms for {name}.  we find: best TE ~ {best:.0f} ms")
    ax.axvline(20, color="gray", ls=":", label="our TE (20 ms)")
    ax.set_xlabel("TE (ms)"); ax.set_ylabel("temperature noise (degC)"); ax.set_ylim(bottom=0)
    ax.legend(fontsize=8); ax.set_title("Best echo time for PRF thermometry (Eq. 19)")
    p.tight_layout(); p.savefig(OUT / "eq19_te_sweep.png", dpi=110); p.close(fig)
    i20 = list(rows[:, 0]).index(20) if 20 in rows[:, 0] else None
    if i20 is not None:
        say(f"   at TE 20 ms the WM noise is {rows[i20, 1] / rows[:, 1].min():.2f}x the best possible "
            f"(but TE = 53 ms needs TR >= ~62 ms -> 6.4 s per image instead of 3 s)")


# ----------------------------------------------------------------------------- fat, p. 12
def fat(tes=(18.85, 20.0)):
    say("== p. 12: partial volume with fat -> over- or underestimation depending on TE")
    medians = []
    for te in tes:
        sc, meta = scanner(te_ms=te, b0_field=False)
        ny, nx = meta["matrix_y"], meta["matrix_x"]
        b = kspace_to_image(sc.acquire(0.0, lambda t: np.full((ny, nx), 37.0)))
        h = kspace_to_image(sc.acquire(0.0, lambda t: np.full((ny, nx), 47.0)))
        err = phase_to_temperature(np.angle(h * np.conj(b)), meta["TE_s"], meta["B0_T"]) - 10
        water = PH["valid"] & ~PH["fat_mask"] & (np.abs(b) > 0.2 * np.abs(b).max())
        dist = ndimage.distance_transform_edt(~PH["fat_mask"]) * 2.0
        near = water & (dist <= 4)
        cyc = (434.2 * te * 1e-3) % 1
        medians.append(np.median(err[near]))
        say(f"   TE {te:5.2f} ms (fat-water phase {cyc * 360:5.1f} deg): +10 degC everywhere -> "
            f"water pixels within 4 mm of fat: median error {np.median(err[near]):+.2f} degC, "
            f"{100 * (err[near] > 0).mean():.0f}% overestimate, p5..p95 {np.percentile(err[near], 5):+.2f}..{np.percentile(err[near], 95):+.2f}; "
            f"> 10 mm from fat: p95 |err| {np.percentile(np.abs(err[water & (dist > 10)]), 95):.2f}")
        np.save(OUT / f"fat_error_TE{te:.2f}.npy", err)
    p = plt()
    fig, ax = p.subplots(1, len(tes), figsize=(5.5 * len(tes), 5))
    for a, te in zip(np.atleast_1d(ax), tes):
        e = np.load(OUT / f"fat_error_TE{te:.2f}.npy")
        im = a.imshow(np.where(PH["valid"] & ~PH["fat_mask"], e, np.nan), origin="lower", cmap="coolwarm", vmin=-2, vmax=2)
        a.contour(PH["fat_mask"], [0.5], colors="k", linewidths=0.5)
        a.set_title(f"TE {te:.2f} ms: error of a uniform +10 degC (degC)\nblack: fat")
        p.colorbar(im, ax=a)
    p.tight_layout(); p.savefig(OUT / "p12_fat_partial_volume.png", dpi=110); p.close(fig)
    flips = np.sign(medians[0]) != np.sign(medians[-1])
    say("   paper: over- or underestimation depending on TE.  we find: the typical error next to fat "
        + ("changes sign" if flips else "does NOT change sign") + f" between TE {tes[0]} and {tes[-1]} ms "
        f"(half a fat-water cycle apart): median {medians[0]:+.2f} vs {medians[-1]:+.2f} degC")


# ----------------------------------------------------------------------------- alpha, p. 9
def alpha(out=Path("results/baseline")):
    say("== p. 9: alpha = -0.009 .. -0.01 ppm/degC in tissue")
    T = np.load(out / "temp_true.npy")
    abl_t = np.load(out / "ablation_true.npy")
    ci, cj = (int(v) for v in PH["tumor_center_idx"])
    res = {}
    for a in (-0.01, -0.009):
        cfg = copy.deepcopy(CFG)
        cfg["recon"]["alpha_ppm"] = a
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            run_recon(cfg, out, make_figure=False)
        dT = np.load(out / "dT_est.npy")
        k = int(np.argmax(T[:, ci, cj]))
        abl = np.load(out / "ablation_est.npy")
        res[a] = (dT[k, ci, cj], int(abl.sum()))
        say(f"   data made with alpha -0.01, recon with {a}: peak {37 + dT[k, ci, cj]:.1f} degC (true {T[k, ci, cj]:.1f}), "
            f"ablation {abl.sum()} px (true {abl_t.sum()})")
    (r1, n1), (r2, n2) = res[-0.01], res[-0.009]
    say(f"   paper: alpha is -0.009 to -0.01 (10%).  we find: the peak rise changes by {100 * (r2 / r1 - 1):+.0f}% "
        f"({r1:.1f} -> {r2:.1f} degC), the ablation zone by {n2 - n1:+d} px of {n1}: the zone edge is steep for this "
        "focus, so the size is robust while the peak temperature is not")
    with contextlib.redirect_stdout(io.StringIO()):
        run_recon(CFG, out, make_figure=False)          # leave the default outputs


if __name__ == "__main__":
    todo = sys.argv[1:] or ["eq18", "eq19", "fat", "alpha"]
    for name in todo:
        globals()[name]()
        say()
    (OUT / "paper_checks.txt").write_text("\n".join(LINES), encoding="utf-8")
    print(f"saved {OUT}/")
