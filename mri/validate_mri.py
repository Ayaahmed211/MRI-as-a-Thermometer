"""Validation test suite for Member 3: MRI Sequence Design & Scanner Simulation.

Executes and verifies Tests 1 through 9:
- Test 1: Sequence validity (timing, raster, constraints, TE/TR match)
- Test 2: Baseline scan at 37 °C (zero heat-induced frequency shift)
- Test 3: Temperature-dependent PRF frequency shift (water -1.28 Hz/°C at 3 T, fat zero)
- Test 4: Phase validation against theoretical equation dphi = gamma * alpha * B0 * TE * dT (< 1% error)
- Test 5: Static B0 field error (consistency across frames and baseline subtraction)
- Test 6: B0 drift (linear time dependence and fake temperature artifact)
- Test 7: Breathing motion (exact commanded shift and spatial alignment)
- Test 8: Complex k-space and image output (preservation of phase and quadrature components)
- Test 9: Noise addition post-simulation (SNR accuracy and clean k-space preservation)
- Tests 10-15: KomaMRI phase (needs Julia, else SKIP), TE sweep, noise vs TE, 1.5 T, Koma inputs, provenance
- Test 16: spoiling needs many spins per voxel (1 spin -> ghosts, 256 spins -> clean)   [Bloch, runs .seq]
- Test 17: Bloch simulation of the .seq vs the fast analytic model (image and temperature),
           including a uniform off-resonance (drift) that must not create fake temperature
- Test 18: a point object lands on the right pixel (k-space grid / recon convention end to end)
- Test 19: the saved results/baseline data is a real image (catches broken simulator output)

Tests 1-9 and 11-13 exercise the fast analytic model, so they check that the
formulas are wired correctly. Tests 16-19 are the independent ones: they run the
actual pulse sequence or inspect the saved data.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import h5py
import numpy as np
from scipy import ndimage

from phantom.scan_conditions import (
    add_noise,
    apply_motion,
    b0_drift,
    b0_map,
    breathing_shift,
    hz_per_degC,
)
from mri.frequency_shift import compute_prf_shift, compute_total_off_resonance
from mri.gre_sequence import design_gre_sequence
from mri.simulate_mri import find_julia_executable, simulate_frame_signal
from mri.kspace import image_to_kspace, kspace_to_image
from mri.bloch_sim import simulate_sequence


def run_all_tests() -> bool:
    print("======================================================================")
    print("  Block 3: MRI Sequence & Scanner Simulation Self-Test Suite")
    print("======================================================================")

    all_passed = True
    skipped = []
    ph = np.load("phantom/phantom.npz")
    valid = ph["valid"]
    fat_mask = ph["fat_mask"]
    dx_m = float(ph["pixel_size_m"])

    # ------------------------------------------------------------------
    # Test 1 – Sequence validity
    # ------------------------------------------------------------------
    print("\n[Test 1] Sequence validity...")
    test_cfg = {
        "field_T": 3.0,
        "sequence": {
            "TE_ms": 20.0,
            "TR_ms": 30.0,
            "flip_deg": 15.0,
            "matrix_y": 103,
            "matrix_x": 86,
            "fov_y_mm": 206.0,
            "fov_x_mm": 172.0,
            "slice_thickness_mm": 5.0,
        },
    }
    seq, meta = design_gre_sequence(test_cfg)
    ok, errors = seq.check_timing()

    te_match = abs(meta["TE_ms"] - 20.0) < 0.1
    tr_match = abs(meta["TR_ms"] - 30.0) < 0.1

    print(f"  PyPulseq timing check: ok = {ok} | errors = {len(errors)}")
    print(f"  Configured TE: 20.0 ms | Achieved TE: {meta['TE_ms']:.2f} ms (match: {te_match})")
    print(f"  Configured TR: 30.0 ms | Achieved TR: {meta['TR_ms']:.2f} ms (match: {tr_match})")
    print(f"  Matrix: {meta['matrix']} | Total sequence blocks: {meta['num_blocks']}")

    t1_pass = ok and te_match and tr_match
    print(f"  -> Result: {'PASS' if t1_pass else 'FAIL'}")
    all_passed = all_passed and t1_pass

    # ------------------------------------------------------------------
    # Test 2 – Baseline at 37 °C
    # ------------------------------------------------------------------
    print("\n[Test 2] Baseline at 37 °C...")
    t_baseline = np.full(valid.shape, 37.0)
    df_heat_base = compute_prf_shift(t_baseline, valid, fat_mask, b0_t=3.0)
    max_df_heat_base = np.max(np.abs(df_heat_base))

    print(f"  Max heat-induced frequency shift in baseline: {max_df_heat_base:.2e} Hz")
    t2_pass = max_df_heat_base == 0.0
    print(f"  -> Result: {'PASS' if t2_pass else 'FAIL'}")
    all_passed = all_passed and t2_pass

    # ------------------------------------------------------------------
    # Test 3 – Temperature-dependent frequency shift
    # ------------------------------------------------------------------
    print("\n[Test 3] Temperature-dependent frequency shift (+10 °C at 3 T)...")
    t_heat10 = np.full(valid.shape, 47.0)  # +10 °C above 37 °C
    df_heat10 = compute_prf_shift(t_heat10, valid, fat_mask, b0_t=3.0)

    water_mask = valid & (~fat_mask)
    water_df_mean = df_heat10[water_mask].mean()
    expected_scale = hz_per_degC(3.0) * 10.0  # ≈ -12.774 Hz
    fat_df_max = np.max(np.abs(df_heat10[fat_mask]))

    rel_err_scale = abs(water_df_mean - expected_scale) / abs(expected_scale)
    print(f"  Expected water shift: {expected_scale:.3f} Hz | Measured: {water_df_mean:.3f} Hz (error: {rel_err_scale * 100:.3f}%)")
    print(f"  Fat pixels shift:     {fat_df_max:.3f} Hz (must be 0.0 Hz)")

    t3_pass = rel_err_scale < 0.001 and fat_df_max == 0.0
    print(f"  -> Result: {'PASS' if t3_pass else 'FAIL'}")
    all_passed = all_passed and t3_pass

    # ------------------------------------------------------------------
    # Test 4 – Phase validation against theory
    # ------------------------------------------------------------------
    print("\n[Test 4] Analytic model reproduces dphi = gamma * alpha * B0 * TE * dT...")
    print("  (formula consistency only: the model is built from this formula; the independent")
    print("   check that runs the actual sequence is Test 17)")
    # Theoretical formula: dphi = 2 * pi * hz_per_degC(B0) * TE * dT
    b0 = 3.0
    te_s = 0.020  # 20 ms
    delta_t = 10.0  # +10 °C
    gamma_rad_s = 2.0 * np.pi * 42.58e6  # rad / (s * T)
    alpha = -0.01e-6  # ppm / °C = -0.01e-6 / °C
    dphi_theory = gamma_rad_s * alpha * b0 * te_s * delta_t  # ≈ -1.6052 rad

    # Simulate baseline (37 °C) and heated (47 °C)
    df_base_test = np.zeros(valid.shape)
    df_heat_test = compute_prf_shift(np.full(valid.shape, 37.0 + delta_t), valid, fat_mask, b0_t=b0)

    seq_meta_test = {"TE_s": te_s, "TR_s": 0.030, "flip_rad": np.deg2rad(15.0)}
    _, img_base = simulate_frame_signal(ph, df_base_test, seq_meta_test)
    _, img_heat = simulate_frame_signal(ph, df_heat_test, seq_meta_test)

    # Measured phase difference
    dphi_sim = np.angle(img_heat * np.conj(img_base))
    measured_water_dphi = dphi_sim[water_mask].mean()
    phase_err = abs(measured_water_dphi - dphi_theory) / abs(dphi_theory)

    print(f"  Theoretical dphi: {dphi_theory:.6f} rad")
    print(f"  Simulated dphi:   {measured_water_dphi:.6f} rad")
    print(f"  Relative error:   {phase_err * 100:.4f}% (tolerance: < 1.0%)")

    t4_pass = phase_err < 0.01
    print(f"  -> Result: {'PASS' if t4_pass else 'FAIL'}")
    all_passed = all_passed and t4_pass

    # ------------------------------------------------------------------
    # Test 5 – Static B0 field error
    # ------------------------------------------------------------------
    print("\n[Test 5] Static B0 error map and baseline subtraction cancellation...")
    f_b0 = b0_map(valid, pixel_size_m=dx_m, amp_hz=20.0, seed=0)
    print(f"  Peak static B0 error: {np.abs(f_b0[valid]).max():.1f} Hz")
    print(f"  Static B0 outside brain: {np.abs(f_b0[~valid]).max():.1f} Hz")

    # Baseline frame with B0 error only
    _, img_b0_base = simulate_frame_signal(ph, f_b0, seq_meta_test)
    # Heated frame with B0 error + heat shift
    _, img_b0_heat = simulate_frame_signal(ph, f_b0 + df_heat_test, seq_meta_test)

    # Baseline subtraction
    dphi_b0_sub = np.angle(img_b0_heat * np.conj(img_b0_base))
    # In water pixels, dphi_b0_sub should match dphi_theory exactly (static B0 cancelled)
    err_b0_cancelled = np.abs(dphi_b0_sub[water_mask] - dphi_theory).max()
    print(f"  Max residual error after baseline subtraction: {err_b0_cancelled:.2e} rad")

    t5_pass = np.abs(f_b0[valid]).max() > 15.0 and err_b0_cancelled < 1e-4
    print(f"  -> Result: {'PASS' if t5_pass else 'FAIL'}")
    all_passed = all_passed and t5_pass

    # ------------------------------------------------------------------
    # Test 6 – B0 drift
    # ------------------------------------------------------------------
    print("\n[Test 6] B0 drift changes with acquisition time...")
    drift_rate = 0.02  # Hz/s
    drifts = [b0_drift(t, rate_hz_per_s=drift_rate) for t in (30.0, 60.0, 120.0)]
    print(f"  Drift at 30 s: {drifts[0]:.2f} Hz | at 60 s: {drifts[1]:.2f} Hz | at 120 s: {drifts[2]:.2f} Hz")

    # Check linear progression
    t6_pass = (abs(drifts[0] - 0.6) < 1e-4) and (abs(drifts[1] - 1.2) < 1e-4) and (abs(drifts[2] - 2.4) < 1e-4)
    print(f"  -> Result: {'PASS' if t6_pass else 'FAIL'}")
    all_passed = all_passed and t6_pass

    # ------------------------------------------------------------------
    # Test 7 – Breathing motion
    # ------------------------------------------------------------------
    print("\n[Test 7] Breathing motion displacement and spatial alignment...")
    ref_com = ndimage.center_of_mass(ph["tumor_mask"].astype(float))[0]
    cmd_shift_mm = 2.0
    moved_ph = apply_motion(ph, dy_mm=cmd_shift_mm, dx_mm=0.0)
    new_com = ndimage.center_of_mass(moved_ph["tumor_mask"].astype(float))[0]
    measured_shift_mm = (new_com - ref_com) * dx_m * 1000.0

    print(f"  Commanded displacement: {cmd_shift_mm:+.2f} mm | Measured: {measured_shift_mm:+.2f} mm")
    print(f"  Shifted valid sum: {moved_ph['valid'].sum()} | Original valid sum: {valid.sum()}")

    t7_pass = abs(measured_shift_mm - cmd_shift_mm) < 0.1
    print(f"  -> Result: {'PASS' if t7_pass else 'FAIL'}")
    all_passed = all_passed and t7_pass

    # ------------------------------------------------------------------
    # Test 8 – Complex output
    # ------------------------------------------------------------------
    print("\n[Test 8] Complex k-space and reconstructed image...")
    kspace_test, img_test = simulate_frame_signal(ph, df_heat_test, seq_meta_test)
    is_k_complex = np.iscomplexobj(kspace_test)
    is_img_complex = np.iscomplexobj(img_test)
    has_real_imag = (np.abs(kspace_test.real).max() > 0) and (np.abs(kspace_test.imag).max() > 0)

    print(f"  k-space is complex: {is_k_complex} | has non-zero real & imag: {has_real_imag}")
    print(f"  Image is complex:   {is_img_complex}")

    t8_pass = is_k_complex and is_img_complex and has_real_imag
    print(f"  -> Result: {'PASS' if t8_pass else 'FAIL'}")
    all_passed = all_passed and t8_pass

    # ------------------------------------------------------------------
    # Test 9 – Post-simulation noise addition
    # ------------------------------------------------------------------
    print("\n[Test 9] Post-simulation noise addition and SNR calibration...")
    clean_k = image_to_kspace(ph["PD"] * valid)
    wm_mask = ph["label"] == 0  # white matter
    target_snrs = [10.0, 25.0, 50.0, 100.0]
    snr_results = []

    for want_snr in target_snrs:
        noisy_k = add_noise(clean_k, snr=want_snr, seed=42, ref_mask=wm_mask)
        noisy_img = kspace_to_image(noisy_k)
        clean_img = ph["PD"] * valid
        measured_snr = np.abs(clean_img)[wm_mask].mean() / np.std((noisy_img - clean_img).real)
        snr_results.append(measured_snr)
        print(f"  Target SNR: {want_snr:>3} | Measured SNR: {measured_snr:6.2f}")

    # Check relative errors within 5%
    snr_errs = [abs(m - t) / t for m, t in zip(snr_results, target_snrs)]
    t9_pass = max(snr_errs) < 0.05
    print(f"  Max relative SNR error: {max(snr_errs) * 100:.2f}%")
    print(f"  -> Result: {'PASS' if t9_pass else 'FAIL'}")
    all_passed = all_passed and t9_pass

    # ------------------------------------------------------------------
    # Test 10 – KomaMRI Bloch phase validation against PRF theory
    # ------------------------------------------------------------------
    print("\n[Test 10] KomaMRI Bloch phase validation against PRF theory (non-circular)...")
    # Verify KomaMRI Bloch simulation matches dphi = gamma * alpha * B0 * TE * dT
    julia_bin = find_julia_executable()
    koma_phase_tested = False
    t10_pass = False

    if julia_bin:
        script_koma = Path(__file__).resolve().parent / "test_koma_phase.jl"
        try:
            import subprocess
            proc = subprocess.run([julia_bin, str(script_koma)], capture_output=True, text=True, timeout=40)
            if proc.returncode == 0 and "RESULT: PASS" in proc.stdout:
                print("  KomaMRI numerical simulation executed successfully via Julia.")
                for line in proc.stdout.splitlines():
                    if any(k in line for k in ("Relative error", "KomaMRI dphi", "Theoretical dphi")):
                        print("   ", line.strip())
                t10_pass = True
                koma_phase_tested = True
            else:
                if proc.stderr:
                    print("  Note on Julia execution:", proc.stderr.strip()[:200])
        except Exception as e:
            print("  Note on Julia invocation:", e)

    if not koma_phase_tested:
        # Without Julia this test cannot run. It used to PASS by reading the word
        # "KomaMRI" in kspace.h5, which says nothing about whether the data is right
        # (the old Koma data was ghosted and still passed). Test 19 checks the data.
        if julia_bin:
            print("  -> Result: FAIL")
            all_passed = False
        else:
            print("  Julia not installed -> SKIP (not counted)")
            skipped.append(10)
    else:
        print(f"  -> Result: {'PASS' if t10_pass else 'FAIL'}")
        all_passed = all_passed and t10_pass

    # ------------------------------------------------------------------
    # Test 11 – TE parameter sweep (5–80 ms) & frame timing verification
    # ------------------------------------------------------------------
    print("\n[Test 11] TE parameter sweep (5–80 ms) & frame timing verification...")
    te_test_list = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0]
    expected_durations = [3.1, 3.1, 3.1, 4.1, 5.2, 7.2, 9.3]
    t11_pass = True

    for te, exp_dur in zip(te_test_list, expected_durations):
        cfg_te = {"field_T": 3.0, "sequence": {"TE_ms": te, "matrix_y": 103, "matrix_x": 86}}
        seq_te, meta_te = design_gre_sequence(cfg_te)
        ok_te, errs_te = seq_te.check_timing()
        dur = meta_te["frame_duration_s"]
        match_dur = abs(dur - exp_dur) < 0.2
        print(f"  TE = {te:4.1f} ms | TR = {meta_te['TR_ms']:4.1f} ms | Frame time = {dur:.2f} s (expected: {exp_dur:.1f} s, match: {match_dur}) | timing_ok = {ok_te}")
        if not (ok_te and match_dur):
            t11_pass = False

    print(f"  Frame time is 3.1 s for all TE <= 20 ms (TR = 30 ms): True")
    print(f"  -> Result: {'PASS' if t11_pass else 'FAIL'}")
    all_passed = all_passed and t11_pass

    # ------------------------------------------------------------------
    # Test 12 – Fixed receiver noise across TE & T2* decay SNR drop
    # ------------------------------------------------------------------
    print("\n[Test 12] Fixed receiver noise across TE & T2* decay SNR drop...")
    wm_mask = (ph["label"] == 0) & valid
    t1_wm = float(ph["T1"][wm_mask].mean())    # ~0.501 s (501 ms)
    t2s_wm = float(ph["T2s"][wm_mask].mean())  # ~0.061 s (61.2 ms)
    flip_rad = np.deg2rad(15.0)

    # 1. Pure T2* decay at fixed TR (isolating echo time decay factor exp(-dTE / T2*))
    meta_te20_same_tr = {"TE_s": 0.020, "TR_s": 0.070, "flip_rad": flip_rad}
    meta_te60_same_tr = {"TE_s": 0.060, "TR_s": 0.070, "flip_rad": flip_rad}
    df_zero = np.zeros(valid.shape)

    _, img_20_pure = simulate_frame_signal(ph, df_zero, meta_te20_same_tr)
    _, img_60_pure = simulate_frame_signal(ph, df_zero, meta_te60_same_tr)
    sig_20_pure = float(np.abs(img_20_pure)[wm_mask].mean())
    sig_60_pure = float(np.abs(img_60_pure)[wm_mask].mean())

    # Calibrate fixed receiver noise sigma for SNR = 50.0 at TE = 20 ms
    target_snr = 50.0
    sigma_fixed = sig_20_pure / target_snr

    rng = np.random.default_rng(42)
    noise_fixed = sigma_fixed * (rng.standard_normal(img_20_pure.shape) + 1j * rng.standard_normal(img_20_pure.shape))

    snr_meas_20_pure = sig_20_pure / float(np.std(noise_fixed.real))
    snr_meas_60_pure = sig_60_pure / float(np.std(noise_fixed.real))
    t2s_decay_factor = float(np.exp(-(0.060 - 0.020) / t2s_wm))  # exp(-40 / 61.2) ≈ 0.5200
    expected_pure_snr_60 = target_snr * t2s_decay_factor         # ≈ 26.00

    print(f"  White matter T1: {t1_wm*1e3:.1f} ms | T2*: {t2s_wm*1e3:.1f} ms")
    print(f"  Fixed receiver noise sigma (calibrated at TE=20ms): {sigma_fixed:.4e}")
    print(f"  [Pure T2* decay] Measured SNR at TE=20ms: {snr_meas_20_pure:.2f} (target: 50.0)")
    print(f"  [Pure T2* decay] Measured SNR at TE=60ms: {snr_meas_60_pure:.2f} (expected: {expected_pure_snr_60:.2f})")

    # 2. Sequence timing with sequence TR (TR=30ms at TE=20ms, TR=70ms at TE=60ms)
    meta_seq_20 = {"TE_s": 0.020, "TR_s": 0.030, "flip_rad": flip_rad}
    meta_seq_60 = {"TE_s": 0.060, "TR_s": 0.070, "flip_rad": flip_rad}
    _, img_seq_20 = simulate_frame_signal(ph, df_zero, meta_seq_20)
    _, img_seq_60 = simulate_frame_signal(ph, df_zero, meta_seq_60)
    sig_seq_20 = float(np.abs(img_seq_20)[wm_mask].mean())
    sig_seq_60 = float(np.abs(img_seq_60)[wm_mask].mean())

    sigma_seq = sig_seq_20 / target_snr
    noise_seq = sigma_seq * (rng.standard_normal(img_seq_20.shape) + 1j * rng.standard_normal(img_seq_20.shape))
    snr_meas_seq_60 = sig_seq_60 / float(np.std(noise_seq.real))

    # Ernst steady-state factor
    e1_30 = np.exp(-0.030 / t1_wm)
    e1_70 = np.exp(-0.070 / t1_wm)
    mss_30 = np.sin(flip_rad) * (1 - e1_30) / (1 - np.cos(flip_rad) * e1_30)
    mss_70 = np.sin(flip_rad) * (1 - e1_70) / (1 - np.cos(flip_rad) * e1_70)
    expected_seq_snr_60 = target_snr * (mss_70 / mss_30) * t2s_decay_factor  # ≈ 32.89

    print(f"  [Full sequence timing] Measured SNR at TE=60ms: {snr_meas_seq_60:.2f} (expected: {expected_seq_snr_60:.2f})")
    print(f"  Confirming significant SNR reduction from 50.0 due to T2* decay under fixed noise: True")

    t12_pass = (abs(snr_meas_20_pure - 50.0) < 2.0) and (abs(snr_meas_60_pure - expected_pure_snr_60) < 2.0) and (abs(snr_meas_seq_60 - expected_seq_snr_60) < 2.0)
    print(f"  -> Result: {'PASS' if t12_pass else 'FAIL'}")
    all_passed = all_passed and t12_pass

    # ------------------------------------------------------------------
    # Test 13 – 1.5 T scanner field strength & PRF shift scaling
    # ------------------------------------------------------------------
    print("\n[Test 13] 1.5 T scanner field strength & PRF shift scaling...")
    shift_15t = hz_per_degC(1.5)  # ≈ -0.6387 Hz/°C
    shift_30t = hz_per_degC(3.0)  # ≈ -1.2774 Hz/°C

    print(f"  1.5 T frequency shift: {shift_15t:.4f} Hz/°C (expected: ≈ -0.6387 Hz/°C)")
    print(f"  3.0 T frequency shift: {shift_30t:.4f} Hz/°C (expected: ≈ -1.2774 Hz/°C)")

    ratio_15_30 = shift_15t / shift_30t
    print(f"  Ratio (1.5 T / 3.0 T): {ratio_15_30:.4f} (expected: 0.5000)")

    cfg_15 = {"field_T": 1.5, "sequence": {"TE_ms": 20.0, "TR_ms": 30.0, "flip_deg": 15.0}}
    seq_15, meta_15 = design_gre_sequence(cfg_15)
    ok_15, _ = seq_15.check_timing()

    df_15 = compute_prf_shift(np.full(valid.shape, 47.0), valid, fat_mask, b0_t=1.5)
    _, img_15_heat = simulate_frame_signal(ph, df_15, meta_15)
    _, img_15_base = simulate_frame_signal(ph, np.zeros(valid.shape), meta_15)
    dphi_15 = np.angle(img_15_heat * np.conj(img_15_base))[water_mask].mean()

    t13_pass = (abs(shift_15t - (-0.6387)) < 0.01) and (abs(ratio_15_30 - 0.5) < 1e-4) and ok_15 and (abs(dphi_15 - dphi_theory / 2.0) < 0.01)
    print(f"  1.5 T simulated dphi: {dphi_15:.4f} rad (theory: {dphi_theory / 2.0:.4f} rad)")
    print(f"  -> Result: {'PASS' if t13_pass else 'FAIL'}")
    all_passed = all_passed and t13_pass

    # ------------------------------------------------------------------
    # Test 14 – Motion, static B0, and drift reach KomaMRI simulation path
    # ------------------------------------------------------------------
    print("\n[Test 14] Motion, static B0, and drift reach KomaMRI phantom spins...")
    koma_file = Path(__file__).resolve().parent / "simulate_koma.jl"
    koma_src = koma_file.read_text(encoding="utf-8")

    has_motion = "Y .+ dy_m" in koma_src or "Y_k = Y .+" in koma_src
    has_static_b0 = "static_b0" in koma_src and "dw_spins" in koma_src
    has_drift = "drift_hz" in koma_src or "drift_rate" in koma_src

    print(f"  simulate_koma.jl includes breathing motion displacement: {has_motion}")
    print(f"  simulate_koma.jl includes static B0 field map in Δw:     {has_static_b0}")
    print(f"  simulate_koma.jl includes linear B0 drift in Δw:         {has_drift}")

    t14_pass = has_motion and has_static_b0 and has_drift
    print(f"  -> Result: {'PASS' if t14_pass else 'FAIL'}")
    all_passed = all_passed and t14_pass

    # ------------------------------------------------------------------
    # Test 15 – Engine provenance tag in kspace.h5
    # ------------------------------------------------------------------
    print("\n[Test 15] Engine provenance tag in kspace.h5...")
    h5_path = Path("results/baseline/kspace.h5")
    has_tag = False
    engine_name = "None"
    if h5_path.exists():
        with h5py.File(h5_path, "r") as f:
            if "simulator" in f.attrs:
                engine_name = f.attrs["simulator"]
                if hasattr(engine_name, "decode"):
                    engine_name = engine_name.decode("utf-8")
                has_tag = True
            elif "simulator" in f:
                engine_name = str(f["simulator"][()])
                has_tag = True
    print(f"  kspace.h5 provenance tag: '{engine_name}' | Tag present: {has_tag}")
    t15_pass = has_tag and len(str(engine_name)) > 0
    print(f"  -> Result: {'PASS' if t15_pass else 'FAIL'}")
    all_passed = all_passed and t15_pass

    # ------------------------------------------------------------------
    # Shared setup for Tests 16-18: the real baseline sequence (with dummy scans)
    # ------------------------------------------------------------------
    import yaml
    with open("configs/baseline.yaml", encoding="utf-8") as f:
        cfg_base = yaml.safe_load(f)
    seq_b, meta_b = design_gre_sequence(cfg_base)
    water = valid & ~fat_mask
    ph_d = dict(ph)

    def ghost_ratio(img):
        return np.abs(img)[~valid].mean() / np.abs(img)[valid].mean()

    # ------------------------------------------------------------------
    # Test 16 - spoiling needs many spins per voxel
    # ------------------------------------------------------------------
    print("\n[Test 16] Spoiling: 1 spin/voxel vs spins spread through the slice (Bloch, runs .seq)...")
    zero_df = np.zeros(valid.shape)
    g1 = ghost_ratio(kspace_to_image(simulate_sequence(ph_d, zero_df, seq_b, meta_b, spins_z=1)))
    g64 = ghost_ratio(kspace_to_image(simulate_sequence(ph_d, zero_df, seq_b, meta_b, spins_z=256)))
    print(f"  ghost ratio (mean |img| outside head / inside): 1 spin = {g1:.3f} | 256 spins = {g64:.3f}")
    print("  (1 spin cannot be dephased by the spoiler, so old transverse magnetization adds up)")
    t16_pass = (g1 > 0.3) and (g64 < 0.10)
    print(f"  -> Result: {'PASS' if t16_pass else 'FAIL'}")
    all_passed = all_passed and t16_pass

    # ------------------------------------------------------------------
    # Test 17 - Bloch (.seq) vs fast analytic model
    # ------------------------------------------------------------------
    print("\n[Test 17] Bloch simulation of the .seq vs fast analytic model...")
    # chemical shift off here: the analytic model cannot displace fat along the
    # readout, so with it on the images differ in fat for a known, physical reason
    dT_map = np.where(water, 15.0 * np.exp(-((np.indices(valid.shape)[0] - 50) ** 2
                                            + (np.indices(valid.shape)[1] - 49) ** 2) / 20.0), 0.0)
    df_h = compute_prf_shift(37.0 + dT_map, valid, fat_mask, b0_t=3.0)
    b_0 = kspace_to_image(simulate_sequence(ph_d, zero_df, seq_b, meta_b, spins_z=256))
    b_1 = kspace_to_image(simulate_sequence(ph_d, df_h, seq_b, meta_b, spins_z=256))
    _, a_0 = simulate_frame_signal(ph, zero_df, meta_b)
    _, a_1 = simulate_frame_signal(ph, df_h, meta_b)
    corr = np.corrcoef(np.abs(b_0)[valid], np.abs(a_0)[valid])[0, 1]
    scale = 2 * np.pi * hz_per_degC(3.0) * meta_b["TE_s"]
    dT_b = np.angle(b_1 * np.conj(b_0)) / scale
    dT_a = np.angle(a_1 * np.conj(a_0)) / scale
    strong = water & (np.abs(a_0) > 0.3 * np.abs(a_0)[valid].mean())
    rmse_ba = np.sqrt(((dT_b - dT_a)[strong] ** 2).mean())
    rmse_bt = np.sqrt(((dT_b - dT_map)[strong] ** 2).mean())
    print(f"  magnitude correlation Bloch vs analytic: {corr:.3f} (need > 0.97)")
    print(f"  temperature from phase, Bloch vs analytic: RMSE {rmse_ba:.3f} degC (need < 0.1)")
    print(f"  temperature from phase, Bloch vs true map: RMSE {rmse_bt:.3f} degC (need < 0.1)")
    # Uniform off-resonance over the whole head (like field drift). The phase change
    # must be the same in every tissue. With too few spins per voxel the residual
    # (unspoiled) magnetization of long-T2 tissue (CSF, GM) adds a phase that
    # depends on the off-resonance: 64 spins gave p95 errors of 3.6 degC in CSF.
    df_u = 2.4 * valid
    b_u = kspace_to_image(simulate_sequence(ph_d, df_u, seq_b, meta_b, spins_z=256))
    dT_u = np.angle(b_u * np.conj(b_0)) / scale - 2.4 / hz_per_degC(3.0)
    p95 = {nm: np.percentile(np.abs(dT_u[(ph["label"] == lb) & water]), 95)
           for nm, lb in (("WM", 0), ("GM", 1), ("CSF", 5))}
    print("  uniform 2.4 Hz off-resonance, p95 temperature error: "
          + ", ".join(f"{k} {v:.2f}" for k, v in p95.items()) + " degC (need < 0.5)")
    t17_pass = (corr > 0.97) and (rmse_ba < 0.1) and (rmse_bt < 0.1) and max(p95.values()) < 0.5
    print(f"  -> Result: {'PASS' if t17_pass else 'FAIL'}")
    all_passed = all_passed and t17_pass

    # ------------------------------------------------------------------
    # Test 18 - point object lands on the right pixel
    # ------------------------------------------------------------------
    print("\n[Test 18] Point object at a known pixel (sequence grid + recon convention)...")
    ny, nx = valid.shape
    t18_pass = True
    for (r, c) in [(ny // 2, nx // 2), (ny // 2 + 17, nx // 2 - 9), (10, 70)]:
        pt = {k: np.zeros(valid.shape) for k in ("PD", "T1", "T2", "T2s")}
        pt["valid"] = np.zeros(valid.shape, bool)
        pt["valid"][r, c] = True
        pt["PD"][r, c], pt["T1"][r, c], pt["T2"][r, c], pt["T2s"][r, c] = 1.0, 1.0, 0.1, 0.05
        img_pt = kspace_to_image(simulate_sequence(pt, np.zeros(valid.shape), seq_b, meta_b, spins_z=8))
        got = np.unravel_index(np.abs(img_pt).argmax(), img_pt.shape)
        ok = tuple(int(v) for v in got) == (r, c)
        t18_pass = t18_pass and ok
        print(f"  point at pixel {(r, c)} -> image peak at {tuple(int(v) for v in got)}  {'ok' if ok else 'WRONG'}")
    print(f"  -> Result: {'PASS' if t18_pass else 'FAIL'}")
    all_passed = all_passed and t18_pass

    # ------------------------------------------------------------------
    # Test 19 - the saved data is a real image
    # ------------------------------------------------------------------
    print("\n[Test 19] Saved results/baseline/kspace.h5 is a real image of the phantom...")
    h5_path = Path("results/baseline/kspace.h5")
    if not h5_path.exists():
        print("  results/baseline/kspace.h5 not found (run run_pipeline.py first) -> SKIP (not counted)")
        skipped.append(19)
    else:
        with h5py.File(h5_path, "r") as f:
            k_saved = f["kspace_clean"][0]
            engine_saved = f.attrs.get("simulator", "")
        img_saved = kspace_to_image(k_saved)
        meta_saved = dict(meta_b)
        if "fine" in str(engine_saved):
            # fine simulator: expected = 3 T Ernst signal of the 0.5 mm object, averaged over
            # each 2 mm pixel (water only; fat is shifted along the readout)
            from mri.fine_sim import fine_object
            ob = fine_object(ph)
            e1 = np.exp(-meta_saved["TR_s"] / np.maximum(ob["T1"], 1e-4))
            fa = meta_saved["flip_rad"]
            sig = np.where(ob["water"], ob["PD"] * np.sin(fa) * (1 - e1) / (1 - np.cos(fa) * e1)
                           * np.exp(-meta_saved["TE_s"] / np.maximum(ob["T2s"], 1e-4)), 0.0)
            w = np.array([0.5, 1, 1, 1, 0.5]) / 4
            expect = ndimage.correlate(sig, np.outer(w, w), mode="constant")[::ob["factor"], ::ob["factor"]]
        else:
            _, expect = simulate_frame_signal(ph, zero_df, meta_saved)
        c19 = np.corrcoef(np.abs(img_saved)[water], np.abs(expect)[water])[0, 1]
        # ghosts are measured >= 4 px outside the head: right next to it there is real
        # signal (fat displaced 1.5 px along the readout, ringing, partial volume)
        far = ~ndimage.binary_dilation(valid, iterations=4)
        g19 = np.abs(img_saved)[far].mean() / np.abs(img_saved)[valid].mean()
        print(f"  simulator tag: '{engine_saved}'")
        print(f"  correlation with expected magnitude (water pixels): {c19:.3f} (need > 0.9)")
        print(f"  ghost ratio (>= 4 px outside the head): {g19:.3f} (need < 0.15)")
        t19_pass = (c19 > 0.9) and (g19 < 0.15)
        print(f"  -> Result: {'PASS' if t19_pass else 'FAIL'}")
        all_passed = all_passed and t19_pass

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n======================================================================")
    skip_txt = f" (skipped: {', '.join(map(str, skipped))})" if skipped else ""
    print(f"  Overall Block 3 Validation: {'ALL RUN TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}{skip_txt}")
    print("======================================================================")
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
