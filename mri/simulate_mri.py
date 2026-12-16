"""MRI scanner simulation and pipeline Stage 3 driver (Member 3).

Four simulators, chosen with `simulator:` in the config:
- "koma"     : KomaMRI.jl (Julia) runs the PyPulseq .seq file (Bloch simulation).
- "bloch"    : mri/bloch_sim.py runs the same .seq file in Python (Bloch,
               isochromats spread through the slice so spoiling works).
- "analytic" : simulate_frame_signal(), the Ernst steady-state formula with
               TE/TR/flip only (assumes perfect spoiling; no gradients, so no
               chemical-shift displacement). Fast, for large parameter sweeps.
               Checked against "bloch": the temperature from the phase
               difference agrees within about 0.04 degC (validate_mri.py).
- "fine"     : mri/fine_sim.py. The 0.5 mm brain with 3 T tissue values, sampled in the
               2 mm k-space with real readout timing (partial volume, fat shift), lines
               acquired at their own times (heating and motion during the image), tissue
               steady states from the Bloch simulation of the .seq. A few s per frame.

Common to all: true temperature -> PRF frequency shift, static B0 error, drift,
breathing motion, noise added to k-space afterwards, outputs in kspace.h5 / .npy.
If "koma" is requested but Julia is not installed, "bloch" is used instead.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np

from phantom.scan_conditions import (
    add_noise,
    apply_motion,
    b0_drift,
    b0_map,
    breathing_shift,
    shift_map,
)
from mri.frequency_shift import compute_total_off_resonance
from mri.gre_sequence import design_gre_sequence
from mri.kspace import image_to_kspace, kspace_to_image
from mri.bloch_sim import simulate_sequence


def simulate_frame_signal(
    phantom_dict: Dict[str, Any],
    df_total_hz: np.ndarray,
    seq_meta: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """FAST ANALYTIC model of one frame of the spoiled GRE (simulator: "analytic").

    Uses only TE, TR and the flip angle of the designed sequence, not its gradients:
    it assumes perfect spoiling and that the whole echo is acquired at TE. For a
    simulation that runs the actual sequence see mri/bloch_sim.py.

    Signal physics:
    - Ernst steady-state transverse magnetization for spoiled GRE:
        M_xy = PD * (sin(alpha) * (1 - E1)) / (1 - cos(alpha) * E1)
      where E1 = exp(-TR / T1).
    - Echo time evolution:
        S(TE) = M_xy * exp(-TE / T2*) * exp(1j * 2 * pi * df_total * TE)
    - 2D Fourier spatial encoding on the centered Cartesian grid the sequence acquires
      (DC at [Ny//2, Nx//2], see mri/kspace.py):
        kspace = image_to_kspace(S)
    - Reconstructed complex image:
        img = kspace_to_image(kspace)

    Parameters
    ----------
    phantom_dict : dict
        Tissue parameter maps ('PD', 'T1', 'T2s', 'valid').
    df_total_hz : np.ndarray
        Total off-resonance map across the slice in Hz.
    seq_meta : dict
        Sequence acquisition parameters containing 'TE_s', 'TR_s', 'flip_rad'.

    Returns
    -------
    kspace : np.ndarray
        Clean complex k-space matrix (shape: Ny, Nx).
    img : np.ndarray
        Clean reconstructed complex image (shape: Ny, Nx).
    """
    valid = np.asarray(phantom_dict["valid"], dtype=bool)
    pd = np.asarray(phantom_dict["PD"], dtype=float)
    t1 = np.maximum(np.asarray(phantom_dict["T1"], dtype=float), 1e-4)
    t2s = np.maximum(np.asarray(phantom_dict["T2s"], dtype=float), 1e-4)

    te_s = float(seq_meta["TE_s"])
    tr_s = float(seq_meta["TR_s"])
    flip_rad = float(seq_meta["flip_rad"])

    # Ernst steady-state longitudinal magnetization tipping
    e1 = np.exp(-tr_s / t1)
    sin_a = np.sin(flip_rad)
    cos_a = np.cos(flip_rad)

    # Ernst steady-state transverse magnetization
    denom = 1.0 - cos_a * e1
    m_ss = np.where(valid, pd * (sin_a * (1.0 - e1)) / np.maximum(denom, 1e-6), 0.0)

    # Transverse relaxation T2* decay and phase accumulation over TE
    t2s_decay = np.exp(-te_s / t2s)
    phase_acc = np.exp(1j * (2.0 * np.pi * df_total_hz * te_s))

    # Complex transverse magnetization at echo time TE
    s_te = np.where(valid, m_ss * t2s_decay * phase_acc, 0.0)

    # Spatial Fourier encoding: scanner k-space trajectory
    kspace = image_to_kspace(s_te)
    img = kspace_to_image(kspace)

    return kspace, img


def run_mri_simulation(
    cfg: Dict[str, Any],
    out_dir: Optional[str | Path] = None,
    show: bool = False,
    engine: str = "bloch",
) -> Dict[str, Any]:
    """Execute the complete Stage 3 MRI sequence and scanner simulation in Python.

    engine : "bloch" (runs the PyPulseq sequence, mri/bloch_sim.py) or
             "analytic" (Ernst formula, simulate_frame_signal).

    Parameters
    ----------
    cfg : dict
        Full configuration dictionary.
    out_dir : str or Path, optional
        Output folder (defaults to results/<cfg['name']>).
    show : bool
        Whether to display preview figures interactively.

    Returns
    -------
    dict
        Dictionary containing simulated k-space, reconstructed images, and metadata.
    """
    if out_dir is None:
        out_dir = Path("results") / cfg["name"]
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Virtual Patient Phantom
    phantom_path = Path(cfg["phantom"])
    if not phantom_path.exists():
        raise FileNotFoundError(f"Phantom file not found: {phantom_path}")
    phantom_base = np.load(phantom_path)

    valid = phantom_base["valid"]
    pixel_size_m = float(phantom_base["pixel_size_m"])
    tumor_mask = phantom_base["tumor_mask"]

    # 2. Load Ground-Truth Temperature and Timestamps from Block 2
    temp_true_path = out_dir / "temp_true.npy"
    t_true_path = out_dir / "t.npy"
    if not temp_true_path.exists() or not t_true_path.exists():
        raise FileNotFoundError(
            f"Ground-truth temperature files missing in {out_dir}. "
            "Please run Block 2 (heat model) first."
        )

    temp_true = np.load(temp_true_path)  # Shape: (N_frames, Ny, Nx)
    t_true = np.load(t_true_path)        # Shape: (N_frames,)
    num_frames = len(t_true)

    # 3. Design Spoiled GRE Sequence using PyPulseq
    seq_path_results = out_dir / "gre_sequence.seq"
    seq_path_mri = Path("mri/gre_sequence.seq")

    seq, seq_meta = design_gre_sequence(cfg, output_path=seq_path_results)
    # Also save a copy inside mri/ as specified
    try:
        seq_path_mri.parent.mkdir(parents=True, exist_ok=True)
        seq.write(str(seq_path_mri))
    except Exception:
        pass

    tr_s = seq_meta["TR_s"]
    te_s = seq_meta["TE_s"]
    matrix_y = seq_meta["matrix_y"]
    matrix_x = seq_meta["matrix_x"]
    b0_t = seq_meta["B0_T"]
    frame_duration_s = seq_meta["frame_duration_s"]

    print(f"  MRI sequence: {seq_meta['sequence_type']} | B0 = {b0_t:.1f} T")
    print(f"  TE = {seq_meta['TE_ms']:.2f} ms | TR = {seq_meta['TR_ms']:.2f} ms | Flip = {seq_meta['flip_deg']:.1f}°")
    print(f"  Matrix = {matrix_y} x {matrix_x} | Single frame duration = {frame_duration_s:.2f} s")

    # 4. Initialize Static B0 Inhomogeneity Map (Consistent across all frames)
    scan_cfg = cfg.get("scan", {})
    seed = int(cfg.get("seed", 0))

    if scan_cfg.get("b0_inhomogeneity", True):
        amp_hz = float(scan_cfg.get("b0_amp_hz", 20.0))
        b0_field = b0_map(valid, pixel_size_m=pixel_size_m, amp_hz=amp_hz, seed=seed, masked=False)
    else:
        b0_field = np.zeros_like(valid, dtype=float)
    static_b0 = b0_field * valid

    # Save static B0 field map so both Python and KomaMRI simulations share it
    np.save(out_dir / "static_b0.npy", static_b0)

    # 5. Timing model (the same one simulate_koma.jl uses)
    # Frame k is an image whose acquisition is CENTERED at t_true[k], so it sees the
    # true temperature temp_true[k] (temperature assumed constant during one image,
    # see README assumptions). Member 5 can then compare temp_est[k] with
    # temp_true[k] directly, with no hidden time lag.
    # (design_gre_sequence checks that one image fits inside one frame interval.)

    kspace_clean = np.zeros((num_frames, matrix_y, matrix_x), dtype=complex)
    images_clean = np.zeros((num_frames, matrix_y, matrix_x), dtype=complex)
    df_heat_all = np.zeros((num_frames, matrix_y, matrix_x), dtype=float)
    df_total_all = np.zeros((num_frames, matrix_y, matrix_x), dtype=float)

    motion_enabled = bool(scan_cfg.get("motion", False))
    motion_amp_mm = float(scan_cfg.get("motion_amp_mm", 2.0))
    # true : the field error moves with the head (it comes from the head's own susceptibility)
    # false: it stays in the scanner (shim residual); the head moves through it, so a moved
    #        pixel sees a different field. Reality is a mix (paper p. 13-14).
    b0_moves = bool(scan_cfg.get("b0_moves_with_tissue", True))
    breathing_period_s = float(scan_cfg.get("breathing_period_s", 4.0))

    if engine not in ("bloch", "analytic", "fine"):
        raise ValueError(f"engine must be 'bloch', 'analytic' or 'fine', got {engine!r}")
    spins_z = int(cfg.get("spins_per_voxel", 256))
    print(f"  Python simulator: {engine}" + (f" ({spins_z} spins/voxel)" if engine == "bloch" else ""))
    print(f"  Simulating {num_frames} acquisition frames (1 baseline + {num_frames - 1} dynamic)...")

    def simulate_at(t_k, t_frame):
        """One image acquired around time t_k with true temperature map t_frame."""
        # Apply breathing displacement if enabled
        if motion_enabled:
            dy_mm = float(breathing_shift(t_k, amp_mm=motion_amp_mm, period_s=breathing_period_s))
            phantom_current = apply_motion(phantom_base, dy_mm=dy_mm, dx_mm=0.0)
            t_frame_current, _ = shift_map(t_frame, valid, dy_mm=dy_mm, dx_mm=0.0, pixel_size_m=pixel_size_m)
            if b0_moves:
                b0_current, _ = shift_map(static_b0, valid, dy_mm=dy_mm, dx_mm=0.0, pixel_size_m=pixel_size_m)
            else:
                b0_current = b0_field * phantom_current["valid"]
        else:
            phantom_current = phantom_base
            t_frame_current = t_frame
            b0_current = static_b0

        # Compute composite scanner off-resonance map
        df_total, df_heat, _, _ = compute_total_off_resonance(
            phantom=phantom_current,
            temp_map=t_frame_current,
            t_s=t_k,
            cfg=cfg,
            static_b0=b0_current,
        )

        # Simulate scanner signal acquisition
        if engine == "fine":                      # done below, line by line in time
            return None, None, df_heat, df_total
        if engine == "bloch":
            k_clean = simulate_sequence(phantom_current, df_total, seq, seq_meta, spins_z=spins_z)
            img_clean = kspace_to_image(k_clean)
        else:
            k_clean, img_clean = simulate_frame_signal(
                phantom_dict=phantom_current,
                df_total_hz=df_total,
                seq_meta=seq_meta,
            )
        return k_clean, img_clean, df_heat, df_total

    for k in range(num_frames):
        t_k = float(t_true[k])
        # Frame 0 = baseline before heating, 37 degC
        t_frame = np.full((matrix_y, matrix_x), 37.0) if k == 0 else temp_true[k]
        k_clean, img_clean, df_heat, df_total = simulate_at(t_k, t_frame)
        kspace_clean[k] = k_clean
        images_clean[k] = img_clean
        df_heat_all[k] = df_heat
        df_total_all[k] = df_total

    # 5b. Optional baseline library (for multi-baseline motion correction, Member 4):
    # extra 37 degC images acquired every frame_dt_s BEFORE heating (t < 0), so the
    # patient is caught at different positions of the motion cycle (paper p. 14).
    n_lib = int(scan_cfg.get("baseline_library_frames", 0))
    frame_dt = float(cfg.get("frame_dt_s", 3.0))
    t_lib = -frame_dt * np.arange(n_lib, 0, -1, dtype=float)
    kspace_lib_clean = np.zeros((n_lib, matrix_y, matrix_x), dtype=complex)
    if n_lib:
        print(f"  Simulating {n_lib} baseline-library frames before heating (t = {t_lib[0]:.0f} .. {t_lib[-1]:.0f} s)...")
    if engine != "fine":
        for j, t_j in enumerate(t_lib):
            kspace_lib_clean[j] = simulate_at(float(t_j), np.full((matrix_y, matrix_x), 37.0))[0]
    else:
        from mri.fine_sim import FineScanner, temperature_clock
        print("  Fine simulator: Bloch steady state per tissue, then 0.5 mm object -> 2 mm k-space ...")
        scanner = FineScanner(cfg, phantom_base, seq, seq_meta, b0_field, spins_z=spins_z)
        temp_at = temperature_clock(t_true, temp_true)
        baseline_37 = lambda t: np.full((matrix_y, matrix_x), 37.0)
        for k in range(num_frames):
            # frame 0 is the baseline, acquired before heating starts
            kspace_clean[k] = scanner.acquire(float(t_true[k]), baseline_37 if k == 0 else temp_at)
            images_clean[k] = kspace_to_image(kspace_clean[k])
        for j, t_j in enumerate(t_lib):
            kspace_lib_clean[j] = scanner.acquire(float(t_j), baseline_37)

    # 6. Noise Addition in K-Space (After Simulation)
    snr_req = scan_cfg.get("snr", None)
    if snr_req is not None and snr_req > 0:
        # Reference white matter region for SNR calibration
        wm_label = 0
        if "label" in phantom_base:
            lab = phantom_base["label"]
            valid_labels = lab[valid]
            wm_label = int(np.bincount(valid_labels[valid_labels >= 0]).argmax())
        ref_mask = (phantom_base["label"] == wm_label) & valid & (~phantom_base.get("fat_mask", np.zeros_like(valid)))

        kspace_noisy = add_noise(kspace_clean, snr=float(snr_req), seed=seed, ref_mask=ref_mask)
        if n_lib:
            # frame 0 goes first only so the noise level is calibrated exactly as above;
            # a different seed gives the library its own, independent noise.
            kspace_lib = add_noise(np.concatenate([kspace_clean[:1], kspace_lib_clean]),
                                   snr=float(snr_req), seed=seed + 1, ref_mask=ref_mask)[1:]
        mri_images = kspace_to_image(kspace_noisy)
    else:
        kspace_noisy = kspace_clean.copy()
        kspace_lib = kspace_lib_clean.copy()
        mri_images = images_clean.copy()

    mri_magnitude = np.abs(mri_images)
    mri_phase = np.angle(mri_images)

    # 7. Save All Deliverables
    # 7A. kspace.h5 (HDF5 format with complete acquisition metadata)
    h5_path = out_dir / "kspace.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("kspace", data=kspace_noisy, compression="gzip")
        h5f.create_dataset("kspace_clean", data=kspace_clean, compression="gzip")
        h5f.create_dataset("t", data=t_true)
        if n_lib:
            h5f.create_dataset("library_kspace", data=kspace_lib, compression="gzip")
            h5f.create_dataset("library_t", data=t_lib)

        # Datasets & attributes for easy loading by Member 4
        h5f.create_dataset("TE", data=te_s)
        h5f.create_dataset("TR", data=tr_s)
        h5f.create_dataset("flip_angle", data=seq_meta["flip_deg"])
        h5f.create_dataset("B0", data=b0_t)
        h5f.create_dataset("matrix", data=np.array([matrix_y, matrix_x], dtype=int))
        h5f.create_dataset("fov", data=np.array(seq_meta["fov_m"], dtype=float))

        # Metadata attributes
        h5f.attrs["simulator"] = (
            f"Python Bloch, runs the .seq file ({spins_z} spins/voxel)" if engine == "bloch"
            else "Python fine: 0.5 mm object, 3 T values, timed lines, Bloch steady states" if engine == "fine"
            else "Python analytic (Ernst steady state, ideal spoiling)"
        )
        h5f.attrs["sequence"] = seq_meta["sequence_type"]
        h5f.attrs["TE_s"] = te_s
        h5f.attrs["TR_s"] = tr_s
        h5f.attrs["TE_ms"] = seq_meta["TE_ms"]
        h5f.attrs["TR_ms"] = seq_meta["TR_ms"]
        h5f.attrs["flip_deg"] = seq_meta["flip_deg"]
        h5f.attrs["B0_T"] = b0_t
        h5f.attrs["matrix_y"] = matrix_y
        h5f.attrs["matrix_x"] = matrix_x
        h5f.attrs["pixel_size_m"] = pixel_size_m
        h5f.attrs["slice_thickness_m"] = seq_meta["slice_thickness_m"]
        h5f.attrs["snr"] = float(snr_req) if snr_req else -1.0
        h5f.attrs["seed"] = seed
        h5f.attrs["kspace_convention"] = "centered (DC at [Ny//2, Nx//2]); image = mri.kspace.kspace_to_image(kspace)"

    # 7B. NumPy arrays
    np.save(out_dir / "mri_images.npy", mri_images)
    np.save(out_dir / "mri_magnitude.npy", mri_magnitude)
    np.save(out_dir / "mri_phase.npy", mri_phase)
    np.save(out_dir / "frequency_shift.npy", df_heat_all)

    print(f"  Saved outputs to {out_dir}:")
    print(f"    - kspace.h5 ({h5_path.stat().st_size / 1024:.1f} KB)")
    print(f"    - mri_images.npy (shape: {mri_images.shape}, complex)")
    print(f"    - mri_magnitude.npy (shape: {mri_magnitude.shape})")
    print(f"    - mri_phase.npy (shape: {mri_phase.shape})")
    print(f"    - frequency_shift.npy (shape: {df_heat_all.shape})")
    print(f"    - gre_sequence.seq")

    # 7C. Diagnostic Visualization (mri_preview.png)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # Frame 0: Baseline (t = 0 s)
    im0 = axes[0, 0].imshow(np.where(valid, mri_magnitude[0], np.nan), origin="lower", cmap="gray")
    axes[0, 0].contour(tumor_mask, levels=[0.5], colors="r", linewidths=1.2)
    axes[0, 0].set_title(f"Baseline Magnitude (t = {t_true[0]:.0f} s)")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(np.where(valid, mri_phase[0], np.nan), origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[0, 1].contour(tumor_mask, levels=[0.5], colors="r", linewidths=1.2)
    axes[0, 1].set_title("Baseline Phase (rad)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # Frame at end of heating (t ~ 60 s)
    i_heat = int(np.argmin(np.abs(t_true - cfg.get("heating", {}).get("duration_s", 60.0))))
    im2 = axes[0, 2].imshow(np.where(valid, mri_magnitude[i_heat], np.nan), origin="lower", cmap="gray")
    axes[0, 2].contour(tumor_mask, levels=[0.5], colors="r", linewidths=1.2)
    axes[0, 2].set_title(f"Peak Heating Magnitude (t = {t_true[i_heat]:.0f} s)")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # Phase difference map: arg(S_heat * conj(S_baseline))
    dphi_heat = np.angle(mri_images[i_heat] * np.conj(mri_images[0]))
    im3 = axes[1, 0].imshow(np.where(valid, dphi_heat, np.nan), origin="lower", cmap="coolwarm")
    axes[1, 0].contour(tumor_mask, levels=[0.5], colors="k", linewidths=1.2)
    axes[1, 0].set_title(f"Phase Difference Δφ (t = {t_true[i_heat]:.0f} s)")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    # Heat-induced frequency shift map (Hz)
    im4 = axes[1, 1].imshow(np.where(valid, df_heat_all[i_heat], np.nan), origin="lower", cmap="inferno")
    axes[1, 1].contour(tumor_mask, levels=[0.5], colors="c", linewidths=1.2)
    axes[1, 1].set_title(f"PRF Frequency Shift Δf (Hz)")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    # Time series at tumor center
    ci, cj = phantom_base["tumor_center_idx"]
    dphi_series = np.angle(mri_images[:, ci, cj] * np.conj(mri_images[0, ci, cj]))
    temp_series = temp_true[:, ci, cj]

    ax_time = axes[1, 2]
    line1 = ax_time.plot(t_true, temp_series, "r-", label="True Temp (°C)")
    ax_time.set_xlabel("Time (s)")
    ax_time.set_ylabel("True Temperature (°C)", color="r")
    ax_time.tick_params(axis="y", labelcolor="r")

    ax_phi = ax_time.twinx()
    line2 = ax_phi.plot(t_true, dphi_series, "b--", label="Phase Diff Δφ (rad)")
    ax_phi.set_ylabel("Measured Phase Diff (rad)", color="b")
    ax_phi.tick_params(axis="y", labelcolor="b")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax_time.legend(lines, labels, loc="upper right")
    ax_time.set_title("Tumor Center: Temp & Phase vs Time")

    plt.tight_layout()
    preview_path = out_dir / "mri_preview.png"
    plt.savefig(preview_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    print(f"    - mri_preview.png saved")

    return {
        "kspace": kspace_noisy,
        "kspace_clean": kspace_clean,
        "mri_images": mri_images,
        "mri_magnitude": mri_magnitude,
        "mri_phase": mri_phase,
        "frequency_shift": df_heat_all,
        "t": t_true,
        "meta": seq_meta,
    }


def find_julia_executable() -> Optional[str]:
    """Find local Julia binary path if installed."""
    import shutil
    cmd = shutil.which("julia")
    if cmd:
        return cmd
    candidates = [
        r"C:\Users\suhila\AppData\Local\Programs\julia-1.10.8\bin\julia.exe",
        str(Path.home() / "AppData/Local/Programs/julia-1.10.8/bin/julia.exe"),
    ]
    for c in candidates:
        if Path(c).exists():
            return str(Path(c).resolve())
    return None


def run_mri_stage(cfg: Dict[str, Any], out: Path) -> None:
    """Pipeline Stage 3 entry point."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    # Pre-generate sequence and static B0 map in results directory
    seq_path_results = out / "gre_sequence.seq"
    seq, seq_meta = design_gre_sequence(cfg, output_path=seq_path_results)

    phantom_path = Path(cfg["phantom"])
    if phantom_path.exists():
        phantom_base = np.load(phantom_path)
        valid = phantom_base["valid"]
        pixel_size_m = float(phantom_base["pixel_size_m"])
        scan_cfg = cfg.get("scan", {})
        seed = int(cfg.get("seed", 0))
        if scan_cfg.get("b0_inhomogeneity", True):
            amp_hz = float(scan_cfg.get("b0_amp_hz", 20.0))
            static_b0 = b0_map(valid, pixel_size_m=pixel_size_m, amp_hz=amp_hz, seed=seed)
        else:
            static_b0 = np.zeros_like(valid, dtype=float)
        np.save(out / "static_b0.npy", static_b0)

    preferred_sim = str(cfg.get("simulator", "koma")).lower()
    if preferred_sim == "python":          # old name of the analytic model
        preferred_sim = "analytic"
    if preferred_sim not in ("koma", "bloch", "analytic", "fine"):
        raise ValueError(f"simulator must be koma, bloch, analytic or fine, got {preferred_sim!r}")
    julia_bin = find_julia_executable() if preferred_sim == "koma" else None
    if preferred_sim == "koma" and julia_bin is None:
        print("  [Note] Julia not found: using the Python Bloch simulator (runs the same .seq file).")
    if julia_bin is not None and int(cfg.get("scan", {}).get("baseline_library_frames", 0)) > 0:
        julia_bin = None      # simulate_koma.jl does not write the baseline library
        print("  [Note] baseline_library_frames is only simulated in Python: using the Python Bloch simulator.")

    if julia_bin is not None:
        print(f"  Stage 3: Running KomaMRI.jl Bloch simulator via Julia ({julia_bin})...")
        import subprocess
        import yaml

        cfg_temp = out / "current_run_cfg.yaml"
        with open(cfg_temp, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f)

        script_koma = Path(__file__).resolve().parent / "simulate_koma.jl"
        try:
            res = subprocess.run([julia_bin, str(script_koma), str(cfg_temp)], capture_output=True, text=True)
            if cfg_temp.exists():
                cfg_temp.unlink()

            if res.returncode == 0:
                print("  Stage 3: KomaMRI simulation finished successfully.")
                h5_path = out / "kspace.h5"
                if h5_path.exists():
                    with h5py.File(h5_path, "r") as h5f:
                        kspace_clean = np.array(h5f["kspace_clean"])
                        t_true = np.array(h5f["t"])

                    snr_req = cfg.get("scan", {}).get("snr", None)
                    if snr_req is not None and float(snr_req) > 0:
                        wm_label = 0
                        if "label" in phantom_base:
                            lab = phantom_base["label"]
                            valid_labels = lab[valid]
                            wm_label = int(np.bincount(valid_labels[valid_labels >= 0]).argmax())
                        ref_mask = (phantom_base["label"] == wm_label) & valid & (~phantom_base.get("fat_mask", np.zeros_like(valid)))
                        kspace_noisy = add_noise(kspace_clean, snr=float(snr_req), seed=seed, ref_mask=ref_mask)
                    else:
                        kspace_noisy = kspace_clean.copy()

                    mri_images = kspace_to_image(kspace_noisy)
                    mri_mag = np.abs(mri_images)
                    mri_phase = np.angle(mri_images)

                    with h5py.File(h5_path, "a") as h5f:
                        if "kspace" in h5f:
                            del h5f["kspace"]
                        h5f.create_dataset("kspace", data=kspace_noisy, compression="gzip")
                        h5f.attrs["simulator"] = "KomaMRI.jl (Bloch)"
                        h5f.attrs["snr"] = float(snr_req) if snr_req else -1.0

                    np.save(out / "mri_images.npy", mri_images)
                    np.save(out / "mri_magnitude.npy", mri_mag)
                    np.save(out / "mri_phase.npy", mri_phase)

                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    axes[0].imshow(mri_mag[0], cmap="gray", origin="lower")
                    axes[0].set_title(f"Baseline Mag (t={t_true[0]:.0f}s)")
                    axes[1].imshow(mri_phase[0], cmap="twilight", origin="lower", vmin=-np.pi, vmax=np.pi)
                    axes[1].set_title("Baseline Phase")
                    i_mid = min(len(t_true)-1, 15)
                    dphi = np.angle(mri_images[i_mid] * np.conj(mri_images[0]))
                    axes[2].imshow(dphi, cmap="coolwarm", origin="lower")
                    axes[2].set_title(f"Phase Diff (t={t_true[i_mid]:.0f}s)")
                    plt.tight_layout()
                    plt.savefig(out / "mri_preview.png", dpi=120)
                    plt.close(fig)
                    return
            else:
                print("  [Warning] KomaMRI simulation failed. Falling back to Python simulation.")
                if res.stderr:
                    print("  Julia stderr:", res.stderr[:300])
        except Exception as e:
            print("  [Warning] Julia execution exception:", e)

    # Python simulators (also the fallback when Koma is unavailable or fails)
    engine = preferred_sim if preferred_sim in ("analytic", "fine") else "bloch"
    print(f"  Stage 3: Running Python {engine} scanner simulation...")
    run_mri_simulation(cfg, out_dir=out, engine=engine)


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description="Run Block 3: MRI Sequence & Scanner Simulation")
    parser.add_argument("--config", default="configs/baseline.yaml", help="Path to experiment YAML configuration")
    parser.add_argument("--show", action="store_true", help="Display diagnostic preview window")
    parser.add_argument("--engine", default="bloch", choices=["bloch", "analytic", "fine"], help="Python simulator")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out = Path("results") / cfg["name"]
    run_mri_simulation(cfg, out_dir=out, show=args.show, engine=args.engine)
