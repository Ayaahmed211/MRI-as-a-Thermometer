"""Fast, more realistic scanner model (simulator: "fine").

What is different from "analytic" (one pure tissue per 2 mm pixel, image -> FFT):
1. The object is the 0.5 mm brain (phantom/brain_labels_fine.npz); the scanner samples only
   the 2 mm k-space of it. Partial volume and the finite-resolution PSF come out naturally.
2. Every k-space sample gets its own readout time tau = TE + (n - Nx/2) * dwell, so
   off-resonance during the readout acts as in a real scanner: fat (-3.4 ppm = -434 Hz at
   3 T) is displaced by 434 Hz / pixel bandwidth (1.5 pixels here) and T2* decays along kx.
3. Lines are acquired at their own times (groups of `fine_lines_per_segment` lines, each at
   its mid time): temperature and motion change DURING the 3 s image, as in reality.
4. Tissue values for the field strength: 3 T values (table below, with sources) or the
   KomaMRI 1.5 T values when field_T < 2.25.
5. The steady-state signal of every tissue comes from the Bloch simulator (bloch_sim.py)
   running the real .seq file on one voxel: RF spoiling is not perfect, and the complex
   steady state has a small tissue-dependent phase (about +1.1 degC equivalent in CSF at
   TE 20 ms). The analytic Ernst formula has no such phase.

Cost: a few seconds per frame (Bloch tissue table: a few seconds once).
"""

from pathlib import Path

import numpy as np
from scipy import ndimage

from mri.bloch_sim import simulate_sequence
from phantom.scan_conditions import breathing_shift, hz_per_degC

GAMMA_BAR = 42.58e6

# label code -> (name, PD, T1 [s], T2 [s], T2* [s], chemical shift [ppm])
# 3 T values: WM, GM, muscle T1/T2: Stanisz et al., MRM 54:507 (2005), measured at 3 T.
# WM, GM T2*: Peters et al., MRI 25:748 (2007), 3 T. Fat T1/T2: Gold et al., AJR 183:343
# (2004), 3 T. Fat shift -3.4 ppm (field independent in ppm). CSF T1 ~4 s (water at body
# temperature, field independent). Others: KomaMRI defaults (BrainWeb).
TISSUES_3T = {
    23:  ("CSF",         1.00, 4.000, 0.329, 0.058, 0.0),
    46:  ("GM",          0.86, 1.820, 0.099, 0.066, 0.0),
    70:  ("WM",          0.77, 1.084, 0.069, 0.053, 0.0),
    93:  ("FAT1",        1.00, 0.371, 0.133, 0.058, -3.4),
    116: ("MUSCLE",      1.00, 1.412, 0.050, 0.030, 0.0),
    139: ("SKIN/MUSCLE", 1.00, 0.569, 0.329, 0.058, 0.0),
    162: ("SKULL",       0.00, 1.000, 0.001, 0.001, 0.0),
    185: ("VESSELS",     0.00, 1.000, 0.001, 0.001, 0.0),
    209: ("FAT2",        1.00, 0.371, 0.133, 0.058, -3.4),
    232: ("DURA",        1.00, 2.569, 0.329, 0.058, 0.0),
    255: ("MARROW",      0.77, 0.500, 0.070, 0.061, 0.0),
}
# 1.5 T: the KomaMRI / BrainWeb values (the same numbers as the 2 mm phantom.npz, read from it
# label by label). Koma gives FAT2 white-matter values; here FAT2 = FAT1, as in the 3 T table.
TISSUES_1P5T = {
    23:  ("CSF",         1.00, 2.569, 0.329, 0.058, 0.0),
    46:  ("GM",          0.86, 0.833, 0.083, 0.069, 0.0),
    70:  ("WM",          0.77, 0.500, 0.070, 0.061, 0.0),
    93:  ("FAT1",        1.00, 0.350, 0.070, 0.058, -3.4),
    116: ("MUSCLE",      1.00, 0.900, 0.047, 0.030, 0.0),
    139: ("SKIN/MUSCLE", 1.00, 0.569, 0.329, 0.058, 0.0),
    162: ("SKULL",       0.00, 1.000, 0.001, 0.001, 0.0),
    185: ("VESSELS",     0.00, 1.000, 0.001, 0.001, 0.0),
    209: ("FAT2",        1.00, 0.350, 0.070, 0.058, -3.4),
    232: ("DURA",        1.00, 2.569, 0.329, 0.058, 0.0),
    255: ("MARROW",      0.77, 0.500, 0.070, 0.061, 0.0),
}


def tissues_for(field_t):
    """Tissue table for the field strength (3 T table at 2.25 T and above, else 1.5 T)."""
    return TISSUES_3T if field_t >= 2.25 else TISSUES_1P5T


TUMOR_SCALE = (1.15, 1.30, 1.40, 1.30)      # PD, T1, T2, T2* (same assumption as make_phantom.py)


# ----------------------------------------------------------------------------- object
def fine_object(coarse, labels_path="phantom/brain_labels_fine.npz", tissues=TISSUES_3T):
    """Tissue maps on the 0.5 mm grid. Tumor: same disk as the coarse phantom."""
    d = np.load(labels_path)
    lab, f = d["labels"].astype(int), int(d["factor"])
    fine_px = float(coarse["pixel_size_m"]) / f
    keys = ("PD", "T1", "T2", "T2s", "cs_ppm")
    maps = {k: np.zeros(lab.shape) for k in keys}
    for code, (_, pd, t1, t2, t2s, cs) in tissues.items():
        m = lab == code
        for k, v in zip(keys, (pd, t1, t2, t2s, cs)):
            maps[k][m] = v
    tissue_id = lab.copy()
    # tumor: disk of the coarse phantom (5 mm radius) at the same center
    ci, cj = (int(v) for v in coarse["tumor_center_idx"])
    radius_m = 0.005
    R, C = np.indices(lab.shape)
    tumor = (np.hypot(R - f * ci, C - f * cj) * fine_px <= radius_m) & (maps["PD"] > 0) & (maps["cs_ppm"] == 0)
    for k, s in zip(("PD", "T1", "T2", "T2s"), TUMOR_SCALE):
        maps[k][tumor] *= s
    tissue_id[tumor] += 1000                       # separate entry in the Bloch table
    maps["T2s"] = np.minimum(maps["T2s"], maps["T2"])
    maps.update(tissue_id=tissue_id, tumor=tumor, water=(maps["PD"] > 0) & (maps["cs_ppm"] == 0),
                factor=f, pixel_size_m=fine_px)
    return maps


def steady_state_table(obj, seq, meta, spins_z=256):
    """Complex steady-state transverse magnetization (at the echo, without T2* decay and
    off-resonance) of every tissue, from the Bloch simulation of the real sequence on one
    voxel at the isocenter. Returns {tissue_id: complex} per unit PD."""
    ny, nx = int(meta["matrix_y"]), int(meta["matrix_x"])
    te = float(meta["TE_s"])
    table = {}
    for tid in np.unique(obj["tissue_id"]):
        m = obj["tissue_id"] == tid
        pd = obj["PD"][m][0]
        if pd <= 0:
            continue
        one = {k: np.zeros((ny, nx)) for k in ("PD", "T1", "T2", "T2s")}
        valid = np.zeros((ny, nx), bool)
        valid[ny // 2, nx // 2] = True
        for k in one:
            one[k][valid] = obj[k][m][0]
        one["PD"][valid] = 1.0
        one["valid"] = valid
        k = simulate_sequence(one, np.zeros((ny, nx)), seq, meta, spins_z=spins_z)
        # one voxel at the origin: every k-space sample is its signal / sqrt(N); the DC
        # sample is read at TE, so remove the T2* decay to TE
        table[int(tid)] = k[ny // 2, nx // 2] * np.sqrt(ny * nx) * np.exp(te / obj["T2s"][m][0])
    return table


# ----------------------------------------------------------------------------- k-space
class FineScanner:
    """Samples the 2 mm k-space of the 0.5 mm object, line by line in time."""

    def __init__(self, cfg, coarse, seq, meta, b0_field_coarse, spins_z=256):
        self.cfg, self.meta = cfg, meta
        self.ny, self.nx = int(meta["matrix_y"]), int(meta["matrix_x"])
        self.te, self.tr = float(meta["TE_s"]), float(meta["TR_s"])
        self.dwell = float(meta["adc_dwell_s"])
        self.b0_t = float(cfg.get("field_T", 3.0))
        scan = cfg.get("scan", {})
        self.motion = bool(scan.get("motion", False))
        self.motion_amp = float(scan.get("motion_amp_mm", 2.0))
        self.period = float(scan.get("breathing_period_s", 4.0))
        self.b0_moves = bool(scan.get("b0_moves_with_tissue", True))
        self.drift_rate = float(scan.get("b0_drift_hz_per_s", 0.0))
        self.lines_per_seg = int(cfg.get("fine_lines_per_segment", 4))

        obj = fine_object(coarse, tissues=tissues_for(self.b0_t))
        self.obj = obj
        f = obj["factor"]
        self.f = f
        FY, FX = obj["PD"].shape
        R, C = np.indices((FY, FX))
        self.R, self.C = R.astype(float), C.astype(float)

        table = steady_state_table(obj, seq, meta, spins_z=spins_z)
        self.table = table
        M = np.zeros((FY, FX), complex)
        for tid, s in table.items():
            m = obj["tissue_id"] == tid
            M[m] = obj["PD"][m] * s
        self.M = M
        self.r2s = np.where(obj["PD"] > 0, 1.0 / np.maximum(obj["T2s"], 1e-4), 0.0)
        self.cs_hz = obj["cs_ppm"] * 1e-6 * GAMMA_BAR * self.b0_t
        self.water = obj["water"].astype(float)

        # field error: the smooth coarse field, on the fine grid (cubic, it is smooth)
        self.b0 = ndimage.map_coordinates(b0_field_coarse, [self.R / f, self.C / f], order=3, mode="nearest")

        # encoding matrices: fine pixel (R, C) sits at coarse coordinate (R/f, C/f)
        dy = float(meta["fov_y_m"]) / self.ny
        dx = float(meta["fov_x_m"]) / self.nx
        y = (np.arange(FY) / f - self.ny // 2) * dy
        x = (np.arange(FX) / f - self.nx // 2) * dx
        ky = (np.arange(self.ny) - self.ny // 2) / float(meta["fov_y_m"])
        kx = (np.arange(self.nx) - self.nx // 2) / float(meta["fov_x_m"])
        self.Ey = np.exp(-2j * np.pi * np.outer(ky, y))          # (ny, FY)
        self.Ex = np.exp(-2j * np.pi * np.outer(x, kx))          # (FX, nx)
        self.tau = self.te + (np.arange(self.nx) - self.nx // 2) * self.dwell
        self.scale = 1.0 / (f * f) / np.sqrt(self.ny * self.nx)  # fine sum -> coarse ortho DFT

    def _state(self, t, temp_coarse):
        """Complex magnetization, decay rate and off-resonance (Hz) on the fine grid at time t."""
        f = self.f
        dy_px = 0.0
        if self.motion:
            dy_px = float(breathing_shift(t, amp_mm=self.motion_amp, period_s=self.period)) / (self.obj["pixel_size_m"] * 1e3)
        src_r = self.R - dy_px                                      # tissue that is now at R
        same = dy_px == 0.0

        def move(a, order=1):
            return a if same else ndimage.map_coordinates(a, [src_r, self.C], order=order, mode="constant")

        M = move(self.M.real) + 1j * move(self.M.imag)
        r2s = move(self.r2s)
        water = move(self.water)
        cs = move(self.cs_hz)
        # temperature is a property of the tissue: sample it where the tissue came from
        temp = ndimage.map_coordinates(temp_coarse, [src_r / f, self.C / f], order=1, mode="nearest")
        b0 = move(self.b0, order=1) if (self.b0_moves and not same) else self.b0
        df = water * hz_per_degC(self.b0_t) * (temp - 37.0) + b0 + self.drift_rate * t + cs
        return M, r2s, df

    def acquire(self, t_center, temp_at):
        """k-space of one image centered at t_center; temp_at(t) -> coarse temperature map."""
        k = np.zeros((self.ny, self.nx), complex)
        n_seg = int(np.ceil(self.ny / self.lines_per_seg))
        for s in range(n_seg):
            lines = np.arange(s * self.lines_per_seg, min((s + 1) * self.lines_per_seg, self.ny))
            t_mid = t_center + (lines.mean() - self.ny // 2) * self.tr
            M, r2s, df = self._state(t_mid, temp_at(t_mid))
            rate = -r2s + 2j * np.pi * df
            A = M * np.exp(rate * self.tau[0])                     # first readout sample
            step = np.exp(rate * self.dwell)
            Ey = self.Ey[lines]
            for n in range(self.nx):
                k[lines, n] = Ey @ (A @ self.Ex[:, n])
                A = A * step
        return k * self.scale


def temperature_clock(t_true, temp_true, baseline_until=0.0):
    """temp_at(t): coarse temperature map at any time (linear between frames).
    Before `baseline_until` (and for the baseline frame) the tissue is at 37 degC."""
    t_true = np.asarray(t_true, float)

    def temp_at(t):
        if t <= baseline_until:
            return np.full(temp_true.shape[1:], 37.0)
        if t >= t_true[-1]:
            return temp_true[-1]
        i = int(np.searchsorted(t_true, t) - 1)
        w = (t - t_true[i]) / (t_true[i + 1] - t_true[i])
        return (1 - w) * temp_true[i] + w * temp_true[i + 1]
    return temp_at
