"""Member 5: how noise (SNR), echo time, field strength and motion change the thermometry.

    python experiments/compare_parameters.py            (about 10 min the first time)

Every case is evaluated with eval/evaluate.py (same metrics as stage 5) and written to
results/compare/: compare_table.txt, compare_parameters.png, one folder per case.

How the cases are made (fast and fair):
- Noise: the noise-free k-space of the baseline run (kspace_clean in kspace.h5) gets new noise
  for every SNR and seed (5 seeds), no new simulation. SNR is the image SNR of white matter.
- Echo time: TE 10 and 15 ms are simulated again (TR, timing and heating unchanged). The
  noise is the SAME absolute scanner noise as the TE 20 ms baseline: add_noise would set it
  relative to each run's own signal and hide that a short TE has more signal (Eq. 19).
- Field: 1.5 T simulated again with the 1.5 T tissue values (mri/fine_sim.py). Two noise
  levels: the same relative noise as 3 T (shows only the halved PRF shift, Eq. 16), and twice
  the relative noise, i.e. SNR proportional to B0 (the usual assumption; real gains vary).
- Motion: the head_motion run (2 mm, multi-baseline correction) as it is in results/.
Same heating everywhere (true tumor peak 65 degC at 60 s).
"""

import copy
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.evaluate import compute_metrics          # noqa: E402
from mri.kspace import kspace_to_image                   # noqa: E402
from recon.thermometry import run_recon                  # noqa: E402

OUT = ROOT / "results" / "compare"
SNRS = (12.5, 25, 50, 100)
SEEDS = range(5)
KEYS = ("rmse_tumor_degC", "rmse_around_tumor_degC", "precision_unheated_degC",
        "bias_unheated_degC", "precision_wm_degC", "dice", "false_ablation_px", "missed_ablation_px",
        "peak_tumor_mean_mr_degC")


def load_cfg(name):
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def wm_sigma(kspace_clean, ph, snr):
    """Absolute noise std (per real/imag part) that gives image SNR `snr` in white matter of frame 0.
    Same reference region as phantom/scan_conditions.add_noise."""
    mag = np.abs(kspace_to_image(kspace_clean[0]))
    valid, lab = ph["valid"], ph["label"]
    wm = int(np.bincount(lab[valid][lab[valid] >= 0]).argmax())
    ref = (lab == wm) & valid & ~ph["fat_mask"]
    return float(mag[ref].mean() / snr)


def simulate(cfg, tag):
    """Stages 2 + 3 into results/compare/sim_<tag>/ (skipped if already there)."""
    from heat.dose import run_dose
    from heat.run_heat import run_heat
    from mri.simulate_mri import run_mri_stage
    src = OUT / f"sim_{tag}"
    if (src / "kspace.h5").exists():
        print(f"  {tag}: simulation found, reused")
        return src
    src.mkdir(parents=True, exist_ok=True)
    print(f"  {tag}: simulating (about 2.5 min) ...", flush=True)
    run_heat(cfg, out=src)
    run_dose(cfg, src)
    run_mri_stage(cfg, src)
    return src


def case(cfg, src, tag, sigma, seed):
    """New noise on src's clean k-space -> recon -> metrics, in results/compare/<tag>/."""
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(src / "kspace.h5", "r") as f:
        clean = f["kspace_clean"][:]
        t, te, b0 = f["t"][:], f["TE"][()], f["B0"][()]
        sim = f.attrs.get("simulator", "")
    rng = np.random.default_rng(seed)
    k = clean + sigma * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape))
    with h5py.File(d / "kspace.h5", "w") as f:
        f.create_dataset("kspace", data=k)
        f.create_dataset("t", data=t)
        f.create_dataset("TE", data=te)
        f.create_dataset("B0", data=b0)
        f.attrs["simulator"] = sim
    for name in ("temp_true.npy", "t.npy", "ablation_true.npy"):
        (d / name).write_bytes((src / name).read_bytes())
    np.save(d / "mri_images.npy", kspace_to_image(k))
    run_recon(cfg, d, make_figure=False)
    m, _, _ = compute_metrics(d, np.load(ROOT / cfg["phantom"]))
    (d / "kspace.h5").unlink()            # 3 MB each, not needed after recon
    return m


def quiet(fn, *a):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def summary(ms):
    """Mean and std over seeds of each metric (None values left out)."""
    out = {}
    for k in KEYS:
        v = [m[k] for m in ms if m[k] is not None]
        out[k] = (float(np.mean(v)), float(np.std(v))) if v else (None, None)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base_cfg = load_cfg("baseline")
    ph = np.load(ROOT / base_cfg["phantom"])
    base_src = ROOT / "results" / "baseline"
    with h5py.File(base_src / "kspace.h5", "r") as f:
        sigma_unit = wm_sigma(f["kspace_clean"][:], ph, 1.0)      # sigma for SNR 1 at 3 T, TE 20
    results = {}

    print("1. noise: SNR x 5 seeds on the baseline k-space")
    for snr in SNRS:
        ms = [quiet(case, base_cfg, base_src, f"snr{snr:g}_s{s}", sigma_unit / snr, s) for s in SEEDS]
        results[f"SNR {snr:g}"] = summary(ms)
        r = results[f"SNR {snr:g}"]
        print(f"   SNR {snr:5g}: precision {r['precision_unheated_degC'][0]:.2f} +- {r['precision_unheated_degC'][1]:.2f}, "
              f"RMSE tumor {r['rmse_tumor_degC'][0]:.2f}, Dice {r['dice'][0]:.2f}, "
              f"false {r['false_ablation_px'][0]:.1f}, missed {r['missed_ablation_px'][0]:.1f}", flush=True)

    m = quiet(case, base_cfg, base_src, "no_noise", 0.0, 0)
    results["no noise"] = {k: (m[k], 0.0) if m[k] is not None else (None, None) for k in KEYS}
    print(f"   no noise : RMSE tumor {m['rmse_tumor_degC']:.2f} (resolution / timing limit), "
          f"precision {m['precision_unheated_degC']:.3f}")

    print("2. echo time (same absolute scanner noise as TE 20 ms, SNR 50 there)")
    results["TE 20 ms"] = results["SNR 50"]
    for te in (10, 15):
        cfg = copy.deepcopy(base_cfg)
        cfg["name"] = f"compare_te{te}"
        cfg["sequence"]["TE_ms"] = te
        src = simulate(cfg, f"te{te}")
        ms = [quiet(case, cfg, src, f"te{te}_s{s}", sigma_unit / 50, s) for s in SEEDS]
        results[f"TE {te} ms"] = summary(ms)

    print("3. field strength 1.5 T")
    cfg = copy.deepcopy(base_cfg)
    cfg["name"] = "compare_1p5T"
    cfg["field_T"] = 1.5
    src = simulate(cfg, "1p5T")
    with h5py.File(src / "kspace.h5", "r") as f:
        sigma_unit_15 = wm_sigma(f["kspace_clean"][:], ph, 1.0)
    for snr, lab in ((50, "1.5 T, SNR 50 (same as 3 T)"), (25, "1.5 T, SNR 25 (SNR ~ B0)")):
        ms = [quiet(case, cfg, src, f"1p5T_snr{snr}_s{s}", sigma_unit_15 / snr, s) for s in SEEDS]
        results[lab] = summary(ms)
    results["3 T, SNR 50"] = results["SNR 50"]

    print("4. motion (results/head_motion, one seed)")
    mot = json.loads((ROOT / "results" / "head_motion" / "metrics.json").read_text(encoding="utf-8"))
    results["2 mm motion, multi-baseline"] = {k: (mot[k], 0.0) if mot[k] is not None else (None, None) for k in KEYS}
    results["no motion"] = results["SNR 50"]

    # ---- table
    f = lambda v: "n/a" if v[0] is None else (f"{v[0]:.2f}" if v[1] == 0 else f"{v[0]:.2f}+-{v[1]:.2f}")
    lines = ["case | RMSE tumor | RMSE around | precision | bias | precision WM | Dice | false px | missed px | peak MR (true 57.9)",
             "---|---|---|---|---|---|---|---|---|---"]
    for name, r in results.items():
        lines.append(" | ".join([name] + [f(r[k]) for k in KEYS]))
    lines.append("")
    lines.append("degC; mean +- std over 5 noise seeds (motion: 1 run). Unheated precision and bias over all frames.")
    (OUT / "compare_table.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "compare_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("\n".join(lines))
    figure(results)


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
    # (a) SNR
    a = ax[0]
    snr = np.array(SNRS)
    for k, lab, c in (("precision_unheated_degC", "precision, all unheated tissue", "C0"),
                      ("precision_wm_degC", "precision, white matter", "C2"),
                      ("rmse_tumor_degC", "RMSE tumor", "C3")):
        m = np.array([results[f"SNR {s:g}"][k][0] for s in SNRS])
        e = np.array([results[f"SNR {s:g}"][k][1] for s in SNRS])
        a.errorbar(snr, m, e, fmt="o-", color=c, capsize=3, label=lab)
    p50 = results["SNR 50"]["precision_wm_degC"][0]
    a.plot(snr, p50 * 50 / snr, "k--", lw=1, zorder=5, label="Eq. 18: ~ 1/SNR (through WM at 50)")
    if "no noise" in results:
        a.axhline(results["no noise"]["rmse_tumor_degC"][0], color="C3", ls=":", lw=1,
                  label="RMSE tumor without noise (resolution)")
    a.axhline(1.0, color="gray", lw=0.8, ls="--", label="1 degC target")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(snr); a.set_xticklabels([f"{s:g}" for s in SNRS])
    a.minorticks_off()
    a.set_xlabel("image SNR (white matter)"); a.set_ylabel("degC"); a.set_title("(a) noise")
    a.legend(fontsize=8)

    # (b) TE
    a = ax[1]
    tes = np.array([10, 15, 20])
    for k, lab, c in (("precision_unheated_degC", "precision, all unheated tissue", "C0"),
                      ("precision_wm_degC", "precision, white matter", "C2"),
                      ("rmse_tumor_degC", "RMSE tumor", "C3")):
        m = np.array([results[f"TE {t} ms"][k][0] for t in tes])
        e = np.array([results[f"TE {t} ms"][k][1] for t in tes])
        a.errorbar(tes, m, e, fmt="o-", color=c, capsize=3, label=lab)
    te_f = np.linspace(8, 22, 100)
    th = 1 / (te_f * np.exp(-te_f / 53.0))
    a.plot(te_f, th * results["TE 20 ms"]["precision_wm_degC"][0] / (1 / (20 * np.exp(-20 / 53))),
           "k:", label="Eq. 19 (WM T2* 53 ms)")
    a.set_xlabel("TE (ms), same scanner noise"); a.set_ylabel("degC"); a.set_ylim(bottom=0)
    a.set_title("(b) echo time"); a.legend(fontsize=8)

    def bars(a, names, title):
        x = np.arange(len(names))
        for i, (k, lab, c) in enumerate((("precision_unheated_degC", "precision, unheated", "C0"),
                                         ("rmse_tumor_degC", "RMSE tumor", "C3"),
                                         ("rmse_around_tumor_degC", "RMSE around tumor", "C1"))):
            m = [results[n][k][0] for n in names]
            e = [results[n][k][1] for n in names]
            a.bar(x + (i - 1) * 0.27, m, 0.27, yerr=e, color=c, capsize=3, label=lab)
        for j, n in enumerate(names):
            r = results[n]
            dice = "n/a" if r["dice"][0] is None else f"{r['dice'][0]:.2f}"
            a.annotate(f"Dice {dice}\nfalse {r['false_ablation_px'][0]:.1f}\nmissed {r['missed_ablation_px'][0]:.1f}",
                       (j, 0), xytext=(0, -52), textcoords="offset points", ha="center", fontsize=8,
                       annotation_clip=False)
        a.axhline(1.0, color="gray", lw=0.8, ls="--")
        a.set_xticks(x); a.set_xticklabels(names, fontsize=8)
        a.set_ylabel("degC"); a.set_title(title); a.legend(fontsize=8)

    bars(ax[2], ["3 T, SNR 50", "1.5 T, SNR 50 (same as 3 T)", "1.5 T, SNR 25 (SNR ~ B0)"], "(c) field strength")
    bars(ax[3], ["no motion", "2 mm motion, multi-baseline"], "(d) motion")
    ax[2].set_xticklabels(["3 T\nSNR 50", "1.5 T\nSNR 50", "1.5 T\nSNR 25"], fontsize=8)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.savefig(OUT / "compare_parameters.png", dpi=100)
    plt.close(fig)
    print("saved", OUT / "compare_parameters.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":
        figure(json.loads((OUT / "compare_results.json").read_text(encoding="utf-8")))
    else:
        main()
