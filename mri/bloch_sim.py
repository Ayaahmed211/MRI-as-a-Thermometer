"""Sequence-driven Bloch (isochromat) simulator in Python (Member 3 block).

Why this file exists
--------------------
`simulate_frame_signal` in simulate_mri.py is a fast ANALYTIC model: it puts TE, TR
and the flip angle into the Ernst steady-state formula, i.e. it assumes perfect
spoiling and never looks at the gradients of the designed sequence. KomaMRI runs
the real sequence, but needs Julia. This simulator runs the real sequence in
Python, so the pulse sequence actually shapes the data and the fast model can be
checked against it.

What it simulates (Nishimura ch. 4.5 Bloch equation, 5.2 signal equation, 6 excitation,
7.1 off-resonance, 7.4 contrast)
-------------------------------
- The gradient waveforms, RF phases (RF spoiling) and ADC times/phases are read from
  the PyPulseq sequence object itself (seq.waveforms_and_times()), including the
  dummy scans, the readout prewinder, phase encoding, rewinders and the slice spoiler.
- Every voxel holds `spins_z` isochromats spread through the slice thickness. The
  slice spoiler (4 cycles per slice) dephases them, which is what removes the
  transverse magnetization left from the previous TR. With a single spin per voxel
  (the old Koma setup) spoiling cannot work and the image is full of ghosts.
- Excitation: instantaneous rotation by the flip angle about an axis at the RF phase
  (hard-pulse approximation at the RF center; the slice profile is not modeled).
- Between events: precession by the gradients (phase -2*pi*k.r), off-resonance
  (+2*pi*df*t, same sign as the fast model), T2 decay and T1 recovery.
- Signal: sum over spins, with extra T2' decay so the echo decays with T2* like the
  fast model. Demodulated with the ADC phase.

Output k-space is on the centered grid (see mri/kspace.py) with the same scaling as
the fast model (norm="ortho"), so both can be compared directly.
"""

import numpy as np


def _cumulative_area(t, g):
    """Cumulative integral of a piecewise-linear waveform at its nodes."""
    dt = np.diff(t)
    seg = 0.5 * (g[:-1] + g[1:]) * dt
    return np.concatenate([[0.0], np.cumsum(seg)])


def _k_at(times, wave):
    """k(t) = integral of the gradient (1/m) for one channel, piecewise-linear exact."""
    t, g = wave
    if t.size == 0:
        return np.zeros_like(times)
    cum = _cumulative_area(t, g)
    j = np.clip(np.searchsorted(t, times, side="right") - 1, 0, t.size - 2)
    t0, t1 = t[j], t[j + 1]
    g0, g1 = g[j], g[j + 1]
    tau = np.clip(times - t0, 0.0, None)
    span = np.where(t1 > t0, t1 - t0, 1.0)
    slope = np.where(t1 > t0, (g1 - g0) / span, 0.0)
    k = cum[j] + g0 * tau + 0.5 * slope * tau**2
    # before the first node / after the last node the gradient is zero
    k = np.where(times < t[0], 0.0, k)
    k = np.where(times > t[-1], cum[-1], k)
    return k


def simulate_sequence(phantom, df_hz, seq, meta, spins_z=256):
    """Run the PyPulseq sequence on the phantom.

    Parameters
    ----------
    phantom : dict-like with PD, T1, T2, T2s (s), valid, all (Ny, Nx)
    df_hz : (Ny, Nx) total off-resonance in Hz (heat + B0 + drift + chemical shift)
    seq : pypulseq Sequence from design_gre_sequence
    meta : dict from design_gre_sequence
    spins_z : isochromats per voxel, spread through the slice thickness

    Returns
    -------
    kspace : (Ny, Nx) complex, centered grid, ortho scaling
    """
    ny, nx = int(meta["matrix_y"]), int(meta["matrix_x"])
    dy = float(meta["fov_y_m"]) / ny
    dx = float(meta["fov_x_m"]) / nx
    thk = float(meta["slice_thickness_m"])
    flip = float(meta["flip_rad"])

    valid = np.asarray(phantom["valid"], dtype=bool)
    rows, cols = np.nonzero(valid)
    x = (cols - nx // 2) * dx                       # scanner grid, see mri/kspace.py
    y = (rows - ny // 2) * dy
    z = ((np.arange(spins_z) + 0.5) / spins_z - 0.5) * thk

    rho = np.asarray(phantom["PD"], float)[valid] / spins_z
    t1 = np.maximum(np.asarray(phantom["T1"], float)[valid], 1e-4)
    t2 = np.maximum(np.asarray(phantom["T2"], float)[valid], 1e-4)
    t2s = np.minimum(np.maximum(np.asarray(phantom["T2s"], float)[valid], 1e-4), t2)
    r2p = 1.0 / t2s - 1.0 / t2                      # reversible part, only during the echo
    df = np.asarray(df_hz, float)[valid]

    # ---- events from the sequence itself ----
    waves, exc, _, t_adc, fp_adc = seq.waveforms_and_times()
    t_exc, ph_exc = exc[0], exc[2]
    adc_phase = fp_adc[:, 1]
    n_exc = t_exc.size
    t_end = max(w[0][-1] for w in waves if w[0].size) + 1e-6
    t_bounds = np.append(t_exc, t_end)

    k_exc = np.stack([_k_at(t_bounds, w) for w in waves])     # (3, n_exc+1)
    k_adc = np.stack([_k_at(t_adc, w) for w in waves])         # (3, N_adc)
    n_lines = adc_phase.size
    if t_adc.size != n_lines * nx or n_lines != ny:
        raise ValueError("Sequence ADC layout does not match the matrix size")
    adc_owner = np.searchsorted(t_exc, t_adc.reshape(ny, nx)[:, 0], side="right") - 1

    # ---- spin state: (voxels, spins_z) ----
    mxy = np.zeros((rho.size, spins_z), dtype=complex)
    mz = np.tile(rho[:, None], (1, spins_z))
    m0 = mz.copy()

    # ---- readout precomputation (speed) ----
    # Relative to its own excitation every line has the same sample times and the
    # same kx; ky and kz are constant during a line (no y/z gradient in the readout).
    # So the voxel-level factor "decay x off-resonance x kx-encoding" is the same
    # for all lines and is computed once; per line only a ky phase per voxel remains.
    t_lines = t_adc.reshape(ny, nx)
    k_lines = k_adc.reshape(3, ny, nx) - k_exc[:, adc_owner][:, :, None]   # (3, ny, nx)
    tau = t_lines[0] - t_exc[adc_owner[0]]
    same_tau = np.allclose(t_lines - t_exc[adc_owner][:, None], tau, atol=1e-9)
    same_kx = np.allclose(k_lines[0], k_lines[0][:1], atol=1e-6 * nx / float(meta["fov_x_m"]))
    flat_yz = np.allclose(k_lines[1:], k_lines[1:, :, :1], atol=1e-6 / dy)
    if not (same_tau and same_kx and flat_yz):
        raise ValueError("bloch_sim expects a Cartesian GRE readout (same kx and timing every line)")
    readout = np.exp(
        -np.outer(1.0 / t2 + r2p, tau)
        + 2j * np.pi * (np.outer(df, tau) - np.outer(x, k_lines[0, 0]))
    )                                                                       # (vox, nx)
    ky_line = k_lines[1, :, 0]
    kz_line = k_lines[2, :, 0]

    kspace = np.zeros((ny, nx), dtype=complex)
    line_of_exc = {int(e): i for i, e in enumerate(adc_owner)}
    c, s = np.cos(flip), np.sin(flip)

    for e in range(n_exc):
        # excitation: rotate about an axis in the transverse plane at phase p
        p = ph_exc[e]
        m = mxy * np.exp(-1j * p)
        mx, my = m.real, m.imag
        my_new = my * c - mz * s
        mz = my * s + mz * c
        mxy = (mx + 1j * my_new) * np.exp(1j * p)

        t0 = t_bounds[e]
        if e in line_of_exc:
            i = line_of_exc[e]
            # sum the spins of each voxel (their z phase), add the ky phase,
            # then apply the common readout factor and sum over voxels
            vox = mxy @ np.exp(-2j * np.pi * kz_line[i] * z)                # (vox,)
            vox = vox * np.exp(-2j * np.pi * ky_line[i] * y)
            kspace[i] = (vox @ readout) * np.exp(-1j * adc_phase[i])

        # free evolution until the next excitation
        dt = t_bounds[e + 1] - t0
        dk_tr = k_exc[:, e + 1] - k_exc[:, e]
        vfac = np.exp(-dt / t2) * np.exp(2j * np.pi * (df * dt - (dk_tr[0] * x + dk_tr[1] * y)))
        zfac = np.exp(-2j * np.pi * dk_tr[2] * z)
        mxy = mxy * vfac[:, None] * zfac[None, :]
        mz = m0 + (mz - m0) * np.exp(-dt / t1)[:, None]

    # match the fast model: ortho DFT scaling, and the same echo phase convention
    # (the rotation above leaves the magnetization along -y, i.e. phase -pi/2)
    return kspace * 1j / np.sqrt(ny * nx)
