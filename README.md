# MRI as a Thermometer

Simulating PRF-shift MR thermometry for monitoring MRI-guided thermal ablation
(Medical Imaging I, SBE 4120).

**Idea:** heating changes the resonance frequency of water protons. In a gradient-echo
MRI image this shows up in the *phase*. Comparing the phase before heating with the phase
during heating gives a temperature map of every pixel. We simulate the whole process on a
virtual brain with a tumor, and measure how accurate the MRI thermometer is, because in a
simulation we know the true temperature.

## Project status

| Block | Owner | Status |
|---|---|---|
| 1. Virtual patient, scan conditions, pipeline driver | Member 1 | Done |
| 2. Heat model, thermal dose, true ablation zone | Member 2 | Done (report section left) |
| 3. MRI sequence and simulation (Pypulseq + KomaMRI) | Member 3 | Done |
| 4. Reconstruction and PRF thermometry | Member 4 | Done (incl. motion correction) |
| 5. Evaluation, experiments, figures, animation | Member 5 | Done (metrics, error maps, animation, parameter comparison) |

### Fixes after the review of blocks 1-3 (branch `fixes/members-1-3`)

Each fix is its own commit; the commit message has the full reasoning and numbers.

| Problem | Fix | Why it matters |
|---|---|---|
| Koma images were not a brain (ghosting along y) | 256 spins per voxel through the slice + 80 dummy scans; new Python Bloch simulator that runs the `.seq` | with one spin per voxel spoiling cannot work; the temperature maps would have been wrong |
| Tests passed on broken data | Tests 16-19 run the real sequence / inspect the saved data | the old suite gave PASS to the ghosted Koma data |
| Python simulator did not use the sequence | renamed `analytic`, described honestly, checked against the Bloch run (0.02 degC) | we can defend it in front of the doctor |
| k-space labeled "unshifted" but acquired centered; off-grid by half a sample; Koma image shifted 1-2 pixels | sequence samples exactly the DFT grid; one convention in `mri/kspace.py`; Koma spins on the scanner grid | otherwise the estimated temperature map is misaligned with `temp_true` |
| TE was 19.96 ms, TR 30.06 ms | exact timing (20.000 / 29.000 ms) | TE enters the temperature formula directly |
| Python and Koma used different frame times; one image took 3.09 s for 3 s frames | both: frame k centered at `t[k]`; TR 29 ms | otherwise a hidden time lag shows up as error |
| Configs (Arabic comments) crashed on Windows | open as UTF-8 | the pipeline did not start |
| `results/` and `__pycache__/` were committed | `.gitignore` | stale outputs in Git |

## Quick start

```bash
git clone https://github.com/Ayaahmed211/MRI-as-a-Thermometer.git
cd MRI-as-a-Thermometer
pip install -r requirements.txt

python run_pipeline.py --config configs/baseline.yaml
```

This runs stages 1 to 4 for real (stage 5 prints "not implemented yet") and writes
everything to `results/baseline/`. The `results/` folder is **not** in Git, so everyone
generates it locally with the command above.

Julia and KomaMRI are optional. They are needed to regenerate the raw brain
(`julia phantom/export_phantom.jl`, `phantom/phantom_raw.npz` is already in the repo) and for
the `koma` simulator. Without Julia, stage 3 uses the Python Bloch simulator, which runs the
same `.seq` file (about 5 minutes for the 41 frames).

## Repository layout

```
configs/        one yaml file per experiment (all numbers live here)
phantom/        Member 1: virtual brain, tumor, noise / motion / field-error tools
heat/           Member 2: thermal properties, bioheat solver, heat source, thermal dose
mri/            Member 3: pulse sequence design, scanner simulation, validation tests
recon/          Member 4: k-space -> image -> phase difference -> temperature, dose, ablation
eval/           Member 5: metrics vs the true temperature, error-map figure, animation
experiments/    paper checks (Rieke & Butts Pauly 2008) and the parameter comparison
results/        generated output, not in Git
run_pipeline.py runs the five stages in order from a config file
```

## Conventions everyone must follow

- **Grid:** 103 rows x 86 columns, pixel size 2.0 mm (about 20.6 x 17.2 cm field of view).
  Arrays are indexed `[row, col]` = `[y, x]`.
- **Plots:** use `origin="lower"` in `imshow`, so the brain is the right way up.
- **Units:** temperature in degC, time in seconds, T1 and T2 in **seconds** (not ms),
  frequency shifts in Hz, lengths in meters (millimeters where stated).
- **Frames:** one image every 3 s (`frame_dt_s` in the config). Frame `k` is an image
  centered at `t[k]` and sees `temp_true[k]`, so `temp_est[k]` is compared with `temp_true[k]`.
  One image (103 lines x TR 29 ms = 2.987 s) must fit in one frame; the sequence design
  refuses settings where it does not.
- **k-space is stored centered:** DC at `[51, 43]` (`[Ny//2, Nx//2]`). Always convert with
  `mri.kspace.kspace_to_image` / `image_to_kspace`, never with a bare `np.fft.ifft2`.
  Pixel `[51, 43]` is the scanner isocenter.
- **No hard-coded numbers in code:** read them from the yaml config.
- **Branches:** work in your own folder; run `git pull` before every push.

## Member 1: virtual patient and scan conditions (`phantom/`)

### Virtual brain

| File | What it does |
|---|---|
| `export_phantom.jl` | Julia: takes the 2D brain slice from KomaMRI (`brain_phantom2D()`, 6506 points) and saves `phantom_raw.npz`. |
| `make_phantom.py` | Python: turns the raw points into 103 x 86 images, labels the tissues, inserts a 1 cm tumor, saves one phantom per tumor location. |
| `view_phantom.py` | Quick plot of PD, T1, T2 for checking. |

The brain has 6 tissue types, found from their (T1, T2) values:

| Label | T1 / T2 (ms) | Tissue |
|---|---|---|
| 0 | 500 / 70 | white matter |
| 1 | 833 / 83 | gray matter |
| 2 | 350 / 70 | fat |
| 3 | 569 / 329 | skin |
| 4 | 900 / 47 | muscle |
| 5 | 2569 / 329 | CSF |

The skull has no signal in this phantom (it is the empty ring around the brain).

**Tumor:** disk of radius 5 mm (1 cm diameter, 21 pixels), centered at row 50, column 49,
next to the ventricle. To make it visible it gets PD x 1.15, T1 x 1.30, T2 x 1.40,
T2* x 1.30 compared with normal tissue (**our assumption**, not measured values).

**`phantom/phantom.npz` (the default phantom)** contains:
`PD, T1, T2, T2s` (maps), `label` (tissue number per pixel, -1 outside), `valid` (True inside
the head), `tumor_mask`, `tumor_center_idx` (row, col), `tumor_center_m` (x, y in meters),
`x_axis, y_axis` (meters), `pixel_size_m`.

Other tumor positions (each file has **one** tumor in an otherwise identical brain) are
available for extra experiments: `phantom_deep_wm.npz`, `phantom_gray_matter.npz`,
`phantom_edge_wm.npz`. A picture of all four is in `phantom_locations.png`.

### Scan-condition tools (`phantom/scan_conditions.py`)

Run `python phantom/scan_conditions.py` to execute the self-tests.

| Function | What it does |
|---|---|
| `add_noise(kspace, snr, seed, ref_mask)` | Adds complex Gaussian noise to k-space so that the image SNR equals `snr`. Apply it **after** the MRI simulation. |
| `breathing_shift(t, amp_mm, period_s, phase)` | Displacement in mm at time `t` (sine wave). |
| `apply_motion(phantom, dy_mm, dx_mm)` | Returns a copy of the phantom shifted by that amount. Use it **before** simulating each frame. |
| `b0_map(valid, pixel_size_m, amp_hz, smooth_mm, seed)` | Smooth static field-error map in Hz (zero outside the head). |
| `b0_drift(t, rate_hz_per_s)` | Slow uniform field drift in Hz at time `t`. |
| `hz_per_degC(B0_T, alpha_ppm=-0.01)` | Frequency change per degC: about -1.28 Hz at 3 T and -0.64 Hz at 1.5 T. |

Test results:

- Noise: measured SNR 10.1 / 25.1 / 50.3 / 100.5 for requested 10 / 25 / 50 / 100.
- Motion: the tumor moves exactly as commanded (for example +2.00 mm for +2 mm).
- Field map: peak 20.0 Hz, mean 0, largest jump between neighbouring pixels 0.6 Hz (smooth).
- **Baseline subtraction removes the static field error:** a +10 degC tumor is measured as
  +10.00 degC with 0 error elsewhere (3 T, TE = 20 ms).
- **Drift is not removed by subtraction:** it looks like fake heating. After 30 / 60 / 120 s
  the fake error is 0.47 / 0.94 / 1.88 degC at 3 T and twice that at 1.5 T.

Default values and assumptions (all in the config): motion amplitude 2 mm, breathing period
4 s, along the row axis; field error 20 Hz; drift 0.02 Hz/s (set to 0 in the baseline).
Because the breathing period (4 s) and frame time (3 s) do not match, the brain is scanned in
only 4 repeating positions (0, -2, 0, +2 mm). `configs/head_motion.yaml` uses 4.4 s instead, so
every frame catches a different position.

Two motion options were added for the motion-correction experiment (Member 4):
- `b0_moves_with_tissue` (default `true`, the old behavior): `false` keeps the field error fixed
  in the scanner (shim residual) while the head moves through it.
- `baseline_library_frames` (default 0): extra 37 degC images every `frame_dt_s` before heating
  (t < 0), saved as `library_kspace` / `library_t` in `kspace.h5`; used by multi-baseline.
  (Python simulators only; with `simulator: koma` and a library, the Python Bloch one is used.)

## Member 2: heat model and ground truth (`heat/`)

Run order: `properties.py` (once), then `run_pipeline.py` (calls `run_heat.py` and `dose.py`).

| File | What it does |
|---|---|
| `properties.py` | Maps each tissue to density, specific heat, conductivity and blood perfusion; saves `thermal_props.npz`. Values are approximate literature values (similar to the IT'IS database); cite the source in the report. The tumor gets its own values (assumption: slightly less perfused than gray matter). |
| `solver.py` | 2D Pennes bioheat equation, finite differences. The time step is reduced automatically to stay stable. The border and everything outside the head stay at 37 degC. |
| `run_heat.py` | Adds a Gaussian focal heat source centered on the tumor, heats for `duration_s`, then cools for `cooldown_s`. The source power is found automatically so the peak reaches `peak_C` (the equation is linear in the power). Saves the true temperature. |
| `dose.py` | `cem43(temp, t, cumulative=False)`: thermal dose in equivalent minutes at 43 degC (Sapareto-Dewey, R = 0.5 above 43 degC, 0.25 below). Also writes the true ablation masks. |

Solver tests (`python heat/solver.py`):

- No heating: no change from 37 degC (deviation 0).
- Diffusion of a Gaussian spot compared with the exact solution: peak error 0.38 %.
- Cooling by blood flow only: 5.468 degC (solver) versus 5.473 degC (exact).

Dose tests (`python heat/dose.py`): 43 degC for 10 min gives 10, 44 degC gives 20, 47 degC gives 160, and
47 degC for 1 min gives 16 equivalent minutes. All match the exact values.

### Outputs written to `results/<name>/`

| File | Contents |
|---|---|
| `temp_true.npy` | True temperature, shape (41, 103, 86), degC, one frame every 3 s (0 to 120 s). **This is the answer sheet.** |
| `t.npy` | Frame times in seconds, shape (41,). |
| `cem43_true.npy` | True thermal dose map (equivalent minutes at 43 degC). |
| `ablation_true.npy` | True ablation mask: dose >= 240 min (boolean). |
| `ablation_true_18.npy` | Secondary mask: dose >= 18 min (the lower threshold shown in the reference paper). |
| `heat_preview.png`, `dose_preview.png` | Quick-look figures. |

### Heating plans (configs)

| Config | Focus width (FWHM) | Peak | Tumor pixels ablated (of 21) | Healthy pixels ablated | Healthy pixels with dose >= 18 min |
|---|---|---|---|---|---|
| `baseline.yaml` | 9 mm | 65 degC | 21 | 0 | 12 |
| `narrow_focus.yaml` | 6 mm | 65 degC | 9 | 0 | 0 |
| `mild.yaml` | 9 mm | 45 degC | 0 | 0 | 0 |

- **baseline:** the whole tumor is ablated (84 mm2) and no healthy pixel reaches the ablation
  dose. Source power 3.21 MW/m3. After the 60 s of cooling the peak is 46.9 degC.
- **narrow_focus:** a focus narrower than the tumor spares healthy tissue but leaves most of the
  tumor under-treated.
- **mild:** warming without damage, useful to test whether accuracy depends on the temperature range.

Note for Members 3 and 4: in `baseline` the tumor warms by about 28 degC. At 3 T with TE = 20 ms the
phase changes by about 0.16 rad per degC, so it passes pi after about 19.6 degC. **The phase will wrap
and must be unwrapped.**

## Member 3: MRI Sequence Design and Scanner Simulation (`mri/`)

| File | What it does |
|---|---|
| `gre_sequence.py` | PyPulseq 2D spoiled gradient echo: sinc RF pulse with slice selection and rephaser, phase-encoding table, readout with prewinder and ADC, rewinder, slice spoiler, RF spoiling (117 deg), and `dummy_scans`. Checks timing and gradient limits; saves `gre_sequence.seq`. TE and TR are exact (20.000 / 29.000 ms, measured from the sequence). |
| `frequency_shift.py` | Water PRF shift `hz_per_degC(B0) * (T - 37)` on water pixels only (zero in fat), plus static B0 error, drift and fat chemical shift = total off-resonance. |
| `kspace.py` | The one k-space <-> image convention of the project (centered grid). |
| `bloch_sim.py` | Python Bloch simulator that **runs the `.seq` file**: gradient waveforms, RF phases and ADC times/phases are read from the sequence. 256 spins per voxel spread through the slice so the spoiler works. |
| `simulate_mri.py` | Stage 3 driver: loops over the 41 frames (baseline at 37 degC, heating, cooling), applies motion, B0 error, drift, runs the chosen simulator, adds noise to k-space, saves the outputs. Also holds the fast analytic model `simulate_frame_signal`. |
| `simulate_koma.jl` | KomaMRI (Julia): runs the same `.seq` file on the phantom (256 spins per voxel). |
| `validate_mri.py` | 19 self-tests, see below. |

### Four simulators (`simulator:` in the config)

| Value | What it is | Use it for |
|---|---|---|
| `fine` (default) | `mri/fine_sim.py`: the 0.5 mm brain with 3 T tissue values, sampled in the 2 mm k-space with the real readout timing; lines acquired at their own times; tissue steady states from the Bloch run of the `.seq`. About 3.5 s per frame. | all experiments |
| `koma` | KomaMRI Bloch simulation of the `.seq` file. Falls back to `bloch` if Julia is not installed. | sequence-level reference |
| `bloch` | Python Bloch simulation of the same `.seq` file (`mri/bloch_sim.py`), about 16 s per frame. | the reference run without Julia |
| `analytic` | Ernst steady-state formula with TE, TR, flip angle only: assumes perfect spoiling, no gradients, so no chemical-shift displacement of fat. Very fast. | large parameter sweeps |

The analytic model was checked against `bloch` (Test 17): magnitude correlation 0.999 and the
temperature from the phase difference agrees within 0.02 degC.

#### Why the `fine` simulator (and what it adds)

The other three simulate the 2 mm phantom, where every pixel is one pure tissue, with the
1.5 T values of the KomaMRI phantom. That made the images look like blocks and the results
too good ("inverse crime": data made and reconstructed on the same grid with the same model).
`fine` keeps the scanner and the sequence the same but makes the object realistic:

| Effect | How | Seen in |
|---|---|---|
| Partial volume, finite resolution | 0.5 mm object (`phantom/brain_labels_fine.npz`, BrainWeb labels from KomaMRI's `brain2D.mat`; `phantom/make_phantom_fine.py` checks it lines up exactly with `phantom.npz`), only the 2 mm k-space is sampled | smooth edges; peak temperature measured 27.1 instead of 28.0 degC |
| Fat shift | every sample at its own readout time; fat at -3.4 ppm = -434 Hz at 3 T, pixel bandwidth 291 Hz -> 1.5 pixels | bright scalp fat ring displaced along x |
| Fat leaking into water pixels | the PSF of the bright fat reaches nearby pixels | temperature errors next to fat (paper p. 12) |
| Heating and motion during the image | groups of 4 k-space lines (0.12 s) get their own time | slight lag of the curve during heating |
| 3 T relaxation | WM/GM/muscle T1, T2: Stanisz 2005; WM/GM T2*: Peters 2007; fat: Gold 2004; CSF T1 4 s | T1 contrast; best TE = T2* |
| Imperfect RF spoiling | steady state of each tissue from the Bloch run of the `.seq` (one voxel, 256 spins) | tissue phase up to +1.3 degC-equivalent in CSF; signal 0.92 x Ernst |

`python -m mri.validate_fine` (6 checks): the image lands on the phantom grid (corr 0.98, shift
0.00 px); uniform +10 degC without fat gives 10.000 (p95 error 0.03 degC); with fat the error next
to fat is present (p95 0.34 degC); fat displaced by 1.50 px (expected 1.49); a 0.54 px motion is
measured as 0.55 px (no snapping to whole pixels); repeatable.

### Why spoiling needs many spins per voxel, and why dummy scans

Spoiling removes the transverse magnetization left over from the previous TR by giving the
spins **inside one voxel** different phases (the slice spoiler winds 4 cycles across the slice)
so they cancel. A simulation with **one spin per voxel** cannot do that: the leftover
magnetization adds up from TR to TR and the image is full of ghosts. That is what happened in
the first Koma run (ghost ratio 0.94, correlation with the brain 0.10). With 256 spins spread
through the slice thickness the image is clean (ghost 0.013). 64 or 128 spins look clean too
(ghost 0.03) but are not enough: when the off-resonance changes over the whole image (drift),
long-T2 tissue shows fake temperature errors (p95: CSF 3.6, GM 1.5 degC). 256 spins: < 0.25 degC;
512 gives the same.

The spoiled-GRE signal is only the Ernst steady-state value after the magnetization has settled.
For CSF (longest T1) one time constant is about 13.6 TRs, so `dummy_scans: 80` (about 6 time
constants) are played with the ADC off before each image (Nishimura ch. 7.4).

### Validation (`python mri/validate_mri.py`)

- Tests 1-9, 11-13: sequence timing, PRF shift values, B0 error cancels in the baseline
  subtraction, drift does not, motion, complex outputs, noise calibration, TE sweep, 1.5 T.
  They run the analytic model, so they check that the formulas are wired correctly.
- Test 10: KomaMRI single-spin phase check (needs Julia, otherwise SKIP).
- Tests 14-15: Koma script receives motion / B0 / drift; provenance tag in `kspace.h5`.
- **Test 16:** spoiling: 1 spin/voxel is ghosted (0.756), 256 spins clean (0.013).
- **Test 17:** Bloch run of the `.seq` vs analytic model (image corr 0.999, temperature 0.021 degC),
  and a uniform 2.4 Hz off-resonance gives the same temperature in every tissue (p95 < 0.25 degC).
- **Test 18:** a point object reconstructs exactly at its pixel (k-space grid and recon convention).
- **Test 19:** the saved `results/baseline/kspace.h5` is a real image of the phantom
  (it fails on the first Koma data: corr 0.103).

### Outputs saved to `results/<name>/`

| File | Shape / Format | Contents |
|---|---|---|
| `kspace.h5` | `(41, 103, 86)` complex | `kspace` (with noise) and `kspace_clean`, **centered**; frame times `t`, TE, TR, flip angle, B0, matrix, FOV; attribute `simulator` says which simulator made it. |
| `mri_images.npy` | `(41, 103, 86)` complex | Reconstructed complex images (with noise). |
| `mri_magnitude.npy`, `mri_phase.npy` | `(41, 103, 86)` | Magnitude and phase (`[-pi, pi]`). |
| `frequency_shift.npy` | `(41, 103, 86)` | Heat-induced frequency shift in Hz (the answer for the phase). |
| `static_b0.npy` | `(103, 86)` | Static field error map in Hz. |
| `gre_sequence.seq` | Pulseq file | The sequence that was simulated. |
| `mri_preview.png` | figure | Baseline image and phase, heated image, phase difference, PRF shift, tumor time curve. |

## Member 4: reconstruction and PRF thermometry (`recon/thermometry.py`)

Stage 4 of `run_pipeline.py`. Settings in the `recon:` block of the config.

| Step | What it does | Reference |
|---|---|---|
| 1. Reconstruction | centered 2D inverse DFT of every frame (`kspace_to_image`) | Nishimura 5.7.3 |
| 2. Mask | keep pixels with baseline magnitude > 8 x noise (noise from the image corners); drop fat | phase noise = sigma/A (paper Eq. 18); fat has no PRF shift (paper p. 9-10) |
| 3. Phase difference | `arg(S_k * conj(S_0))`: B0 errors, coil phase and fat shift cancel | paper Eq. 16 |
| 4. Unwrapping | `temporal` (sum of frame-to-frame changes, each < 0.5 rad here), `spatial` (scikit-image), `none` | needed: 28 degC > the 19.6 degC that fits in +-pi at 3 T, TE 20 ms |
| 5. Drift correction | `plane` (fit a + bx + cy), `mean`, `none`, in tissue > 25 mm from the planned focus | paper p. 11 |
| 6. Temperature | `dT = dphi / (2 pi gamma_bar alpha B0 TE)`, alpha = -0.01 ppm/degC | paper Eq. 16 |
| 7. Dose, ablation | CEM43 with `heat.dose.cem43`, ablation where >= 240 min | paper p. 2 |

Motion correction (`recon: motion:`, paper p. 13-15):

| Setting | What it does |
|---|---|
| `motion: none` | single baseline (frame 0) |
| `motion: multibaseline` | every frame uses the library baseline whose magnitude matches it best (compared away from the focus) |
| `motion: referenceless` | no baseline: the background phase of each frame is fitted with a 2nd-order polynomial on a 20-34 mm ring around the planned focus and subtracted; temperature only inside 34 mm |
| `register: true` (default) | the shift of each frame is found by cross-correlating the magnitude with frame 0, and the temperature map is moved back, so the dose is added up in the same tissue (shift is exactly 0 without motion, so nothing changes then) |
| `magnitude_tolerance: 0.2` | a pixel whose magnitude changed > 20% from its baseline has other tissue in it now: its phase is not used in that frame |
| `fat_margin_mm: 4` | also drop tissue within 4 mm of fat: with motion its fat fraction changes, and fat (-3.4 ppm) swamps the PRF change |

The drift plane is fitted robustly (points beyond 3 robust SDs are dropped and the fit repeated),
because edge pixels with motion errors otherwise tilt it. `python -m recon.validate_recon` checks
all of these on synthetic images with a known answer (8 checks).

Outputs in `results/<name>/`: `temp_est.npy` (degC, 37 outside the mask), `dT_est.npy` (NaN outside
the mask), `cem43_est.npy`, `ablation_est.npy`, `recon_mask.npy`, `recon_preview.png`.

Results (`simulator: fine`, SNR 50, 3 T, TE 20 ms; RMSE over all frames in the tumor; in brackets
the earlier 2 mm Bloch data, which was too optimistic):

| Scenario | Unwrap / drift | RMSE tumor | Bias unheated | Precision unheated | Ablation (est vs true px) |
|---|---|---|---|---|---|
| baseline | none / none | 12.40 (12.97) degC | 0.00 | 0.26 degC | 21 vs 21 |
| baseline | temporal / plane | 0.42 (0.28) degC | 0.00 | 0.26 (0.23) degC | 21 vs 21 |
| narrow_focus | temporal / plane | 0.49 (0.30) degC | 0.00 | 0.26 degC | 9 vs 9 (under-treated tumor seen) |
| mild | temporal / plane | 0.20 (0.19) degC | 0.00 | 0.26 degC | 0 vs 0 |
| deep_wm | temporal / plane | 0.41 (0.28) degC | 0.00 | 0.26 degC | 21 vs 21 |
| drift 0.02 Hz/s | temporal / none | 1.31 (1.04) degC | -0.94 degC | 0.61 degC | 18 vs 21 |
| drift 0.02 Hz/s | temporal / plane | 0.42 (0.27) degC | 0.00 | 0.26 degC | 21 vs 21 |

With the realistic object the peak is measured slightly low (27.1 instead of 28.0 degC at
t = 60 s): the 2 mm voxel averages the peak with its surroundings, and the temperature rises
during the 3 s image.

Motion correction, `configs/head_motion.yaml` (2 mm head motion, period 4.4 s, field fixed in the
scanner, 10-image library). One step added per row; error over unheated tissue. With `fine` the
head also moves DURING each image (not only between images):

| Method | RMSE tumor | median / p95 error unheated | Pixels monitored | Ablation est vs true (false in brain / outside; missed) |
|---|---|---|---|---|
| 1. single baseline, temporal unwrap (old) | 1.84 | 0.55 / 9.94 | 6876 | 243 vs 21 (14 / 208) |
| 2. + spatial unwrap | 1.84 | 0.54 / 6.75 | 6876 | 613 vs 21 (108 / 484) |
| 3. + registration | 1.07 | 0.43 / 4.99 | 6559 | 513 vs 21 (118 / 374) |
| 4. + magnitude check, fat margin | 1.51 | 0.31 / 2.47 | 4318 | 201 vs 21 (29 / 154) |
| 5. **multi-baseline** + 2, 3, 4 (config default) | 1.49 | **0.15 / 0.95** | 5637 | **21 vs 21 (0 / 3; 3 missed)** |
| 6. referenceless + 3 | 1.28 | 0.27 / 1.39 | 889 | 21 vs 21 (0 / 0) |
| 7. referenceless + 3, 4 | 1.70 | 0.26 / 1.32 | 889 | 21 vs 21 (0 / 0) |

What this shows:
- Temporal unwrapping is wrong with motion (a pixel's tissue changes between frames, the jumps
  add up as false 2 pi steps): use spatial unwrapping.
- Registration is needed so the dose is added up in the right tissue, but alone it is not enough.
- Single baseline leaves hundreds of false ablation pixels (other tissue moved in, fat). The
  multi-baseline library brings the unheated error to the static level (median 0.15 degC) and the
  ablation zone to 21 vs 21 pixels; these are not the same 21: 3 tumor-edge pixels are missed and
  3 false pixels sit at the edge of the head, where tissue moves in and out of the image (Dice 0.86).
- Referenceless needs no baseline and gets the ablation zone right, but only near the target, and
  it is biased where the image phase is not smooth (CSF: about +1.3 degC, from imperfect RF spoiling).
- What is left (tumor RMSE ~1.5 vs 0.42 without motion) is motion DURING the image: the hot spot
  is blurred and ghosted along y, which no baseline method removes. With heating, the magnitude
  check also rejects 7.5% of the hot-spot pixel-frames (the steep phase across a voxel lowers its
  magnitude); a looser threshold keeps them but lets more false pixels in (0.35: 26 px, 0 missed;
  no check: 32 px). Filling the gaps in time was tried and did not help (RMSE 1.72).
- The scalp is mostly excluded by the fat margin: with motion it cannot be monitored reliably
  without fat suppression.
- (Earlier 2 mm Bloch data, motion only between images: multi-baseline 21 vs 21, RMSE 0.65.)

## Member 5: evaluation (`eval/evaluate.py`, stage 5)

`python run_pipeline.py --config configs/<name>.yaml` now runs all five stages; `--stages 5`
re-runs only the evaluation on saved results (`--stages 45`: recon + evaluation). Output in
`results/<name>/`: `metrics.json`, `eval_error_maps.png`, `eval_animation.gif`.

Metrics (MR - true temperature; frame 0 is the baseline and is left out):

| Metric | Definition |
|---|---|
| RMSE tumor / around tumor | inside the tumor / in a ring up to 5 mm outside it, all frames (target about 1 degC) |
| precision, bias | std and mean of the error in unheated tissue (true rise < 0.5 degC, 3 px margin) |
| precision WM | the same on unheated white matter only: a fixed tissue, so it can be compared with Eq. 18 |
| peak | tumor mean at the hottest frame, MR vs true |
| Dice, false, missed | ablation zone (CEM43 >= 240 min) overlap; Dice is n/a when both zones are empty |

| Scenario | RMSE tumor | RMSE around | precision / bias | peak MR vs true | ablation MR vs true (false, missed), Dice |
|---|---|---|---|---|---|
| baseline | 0.43 | 0.28 | 0.26 / -0.00 | 57.4 vs 57.9 | 21 vs 21 (0, 0), 1.00 |
| narrow_focus | 0.50 | 0.25 | 0.26 / -0.00 | 53.1 vs 53.6 | 9 vs 9 (0, 0), 1.00 |
| mild | 0.20 | 0.21 | 0.26 / -0.00 | 42.9 vs 43.0 | 0 vs 0, n/a |
| deep_wm | 0.42 | 0.27 | 0.26 / -0.00 | 57.5 vs 58.0 | 21 vs 21 (0, 0), 1.00 |
| head_motion (multi-baseline) | 1.51 | 1.19 | 0.66 / -0.01 | 55.6 vs 57.9 | 21 vs 21 (3, 3), 0.86 |

What the evaluation shows:
- Without motion the 1 degC target is met everywhere. The peak is read 0.5 degC low: the MR
  value equals the true map blurred by about half a pixel (2 mm voxel, PSF) plus the temperature
  change during the 3 s image. Even without any noise the tumor RMSE is 0.43 degC: at SNR 50 the
  error in the small tumor (1 cm, only 5 pixels across) is set by resolution, not by noise.
- With motion the target is missed in and around the tumor (1.5 / 1.2 degC): the error map shows
  a red/blue pair at the tumor edge (sub-pixel misregistration of a steep hot spot) and spikes in
  time where the head moves during an image. The ablation zone has the right size but 3 tumor-edge
  pixels are missed and 3 false pixels sit at the edge of the head.
- Dice alone hides errors (1.00 with a 0.5 degC low peak, 0.86 for 6 wrong pixels); the false and
  missed pixel counts say what matters clinically (healthy tissue destroyed / tumor left alive).

### Parameter comparison (`python experiments/compare_parameters.py`, about 10 min the first time)

Noise is varied by adding new noise (5 seeds) to the noise-free k-space of the baseline run, so
only the noise changes. TE 10/15 ms and 1.5 T are simulated again (same heating and timing). For
TE the absolute scanner noise is kept (relative noise would hide that a short TE has more signal).
1.5 T uses the KomaMRI 1.5 T tissue values (`TISSUES_1P5T` in `mri/fine_sim.py`). Figure
`docs/figures/compare_parameters.png`, full table `docs/figures/compare_table.txt`.

| Case | precision WM | precision unheated | RMSE tumor | RMSE around | Dice |
|---|---|---|---|---|---|
| SNR 12.5 / 25 / 50 / 100 | 0.73 / 0.36 / 0.18 / 0.09 | 0.77 / 0.45 / 0.26 / 0.16 | 0.81 / 0.55 / 0.46 / 0.44 | 0.82 / 0.45 / 0.28 / 0.22 | 0.99 / 1 / 1 / 1 |
| no noise | 0.00 | 0.00 | 0.43 | 0.19 | 1.00 |
| TE 10 / 15 / 20 ms | 0.30 / 0.22 / 0.18 | 0.46 / 0.33 / 0.26 | 0.58 / 0.52 / 0.46 | 0.40 / 0.32 / 0.28 | 1 |
| 1.5 T, same SNR (50) | 0.34 | 0.54 | 0.49 | 0.42 | 1 |
| 1.5 T, SNR 25 (SNR ~ B0) | 0.68 | 0.89 | 0.72 | 0.78 | 1 |
| 3 T, 2 mm motion, multi-baseline | 0.23 | 0.66 | 1.51 | 1.19 | 0.86 |

(degC, mean over 5 noise seeds; std 0.00-0.07, see the table file.)

- Noise: white-matter precision halves exactly when the SNR doubles (Eq. 18). The all-tissue value
  falls more slowly because the recon mask keeps more weak, noisy pixels at high SNR (5020 px at
  SNR 12.5, 7062 px without noise). The tumor RMSE flattens at the 0.43 degC resolution limit.
- Echo time: TE 10 ms is 1.66x and TE 15 ms 1.21x noisier than TE 20 ms, as Eq. 19 predicts
  (TE exp(-TE/T2*), WM T2* 53 ms): 0.30 and 0.22 predicted, 0.30 and 0.22 measured.
- Field: at the same image SNR, 1.5 T is 1.9x noisier (the PRF shift in Hz is half, Eq. 16); with
  SNR proportional to B0 as well it is 3.8x noisier (4x expected). The tumor RMSE changes less
  because it is partly the resolution limit; the ablation zone is still found (Dice 1.00): with a
  65 degC peak the dose threshold is crossed far above the noise.
- Motion is the largest error source of all (tumor RMSE 1.5 vs 0.46), larger than going to 1.5 T.

## Paper vs our results (`python experiments/paper_checks.py`)

Each line tests a statement of Rieke & Butts Pauly (2008) with the `fine` simulator. The script
writes its figures and printout to `results/paper_checks/` (not in git); copies for the report are
in `docs/figures/` (see below).

| Paper says | We find |
|---|---|
| Eq. 16: dT = dphi / (gamma alpha B0 TE) | uniform +10 degC (no fat) measured as 10.000 degC, p95 error 0.03 (`validate_fine`) |
| Eq. 18: phase noise = sigma / A | measured / predicted temperature noise = 0.98 over 6483 pixels; WM 0.12 (0.13), GM 0.15 (0.16), CSF 0.27 (0.28) degC |
| Eq. 19: best TE = T2* | TE sweep: best TE 54 ms for WM (T2* 53), 66 ms for GM (T2* 66). Our TE 20 ms has 1.44x the best noise but keeps 3 s per image (TE 53 needs ~6.4 s) |
| p. 9: alpha is -0.009 to -0.01 ppm/degC | using -0.009 instead of -0.01: peak rise +11% (27.1 -> 30.1 degC); ablation zone only +1 px (steep edge) |
| p. 10, 12: fat has no PRF shift; fat partial volume gives over- or underestimation depending on TE | next to fat, typical error -0.71 degC at TE 18.85 ms and +0.15 degC at TE 20 ms (half a fat-water cycle apart); far from fat < 0.5 degC |
| p. 11: field drift looks like heating; a fitted plane removes it | 0.02 Hz/s drift: -0.94 degC average bias over the 120 s without correction (theory -0.94; -1.88 at the end), 0.00 with the plane |
| p. 13-14, Fig. 6: motion breaks baseline subtraction | single baseline: 243 ablated pixels instead of 21 |
| p. 14: multi-baseline library | unheated error back to the static level, ablation 21 vs 21 px (3 missed at the tumor edge, 3 false at the head edge; Dice 0.86) |
| p. 15: referenceless, no baseline | ablation 21 vs 21 near the target; biased where the phase is not smooth (CSF) |

### Figures for the report (`docs/figures/`, copies of the outputs above)

| File | Shows |
|---|---|
| `fine_vs_old_simulator.png` | old 2 mm phantom (blocks, 1.5 T values) vs the `fine` simulator (0.5 mm object, 3 T) |
| `recon_baseline.png` | Member 4 output, baseline: MR temperature vs truth, error, time curve, ablation zone |
| `recon_head_motion_uncorrected.png` | head motion, no correction (zoom on the target; the false pixels are outside it) |
| `recon_head_motion.png` | head motion, multi-baseline correction |
| `motion_ablation_whole_brain.png` | whole slice: no correction 243 px vs multi-baseline 21 vs referenceless 21 (true 21) |
| `eq18_noise_vs_signal.png` | Eq. 18: measured vs predicted temperature noise, every pixel |
| `eq19_te_sweep.png` | Eq. 19: temperature noise vs TE, best TE = T2* |
| `p12_fat_partial_volume.png` | p. 12: error next to fat at two TEs half a fat-water cycle apart |
| `paper_checks.txt` | printout of `experiments/paper_checks.py` |
| `eval_baseline.png` | Member 5, baseline: error maps over time, per-pixel RMS error, error curves, tumor curve, metrics |
| `eval_head_motion.png` | the same with 2 mm head motion (multi-baseline correction) |
| `animation_baseline.gif` | MR image of every frame with the MR temperature rise, tumor curve MR vs true, ablation zone |
| `compare_parameters.png` | Member 5: effect of SNR, TE, field strength and motion on precision and accuracy |
| `compare_table.txt` | all numbers of the parameter comparison |

Notes for Member 5: Dice stays 1.00 even without unwrapping (the dose saturates), so also report
temperature errors; Dice is undefined when both zones are empty (mild); all configs use `seed: 0`,
so every scenario has the same noise (fair for comparing methods, but use several seeds for noise
statistics); with motion, `temp_true` is the temperature of the tissue in its frame-0 position, and
with `register: true` the estimate is in the same position, so they can be compared directly.

## How to use these outputs

**Member 4 (reconstruction & thermometry)** should load `kspace.h5` or `mri_images.npy` from `results/<name>/`:

```python
import h5py
import numpy as np

# Option A: From kspace.h5
with h5py.File("results/baseline/kspace.h5", "r") as f:
    kspace = f["kspace"][:]               # shape (41, 103, 86), complex
    t = f["t"][:]                         # shape (41,), seconds
    TE = f["TE"][()]                      # echo time in seconds (0.02 s)
    B0 = f["B0"][()]                      # field in Tesla (3.0 T)

# Reconstruct complex images if starting from k-space (k-space is CENTERED):
from mri.kspace import kspace_to_image
images = kspace_to_image(kspace)

# Option B: Or directly load pre-reconstructed complex images:
images = np.load("results/baseline/mri_images.npy")

# Complex phase difference against baseline (frame 0):
dphi = np.angle(images * np.conj(images[0]))   # shape (41, 103, 86)

# Next: Member 4 unwraps dphi, masks out fat/background, and converts to temperature:
# dT = dphi / (2 * np.pi * hz_per_degC(B0) * TE)
```

**Member 4 (thermometry)** should reuse the dose function so the estimated and true ablation use the same formula:

```python
from heat.dose import cem43
dose_est = cem43(temp_est, t)           # temp_est: (Nt, 103, 86)
ablation_est = dose_est >= 240
```

Save `temp_est.npy` and `ablation_est.npy` in `results/<name>/` and replace `stage4_recon`.

**Member 5 (evaluation)** compares `dT_est.npy` with `temp_true.npy`, and `ablation_est.npy` with
`ablation_true.npy`: see the Member 5 section above (`eval/evaluate.py`).

## Assumptions to mention in the report

- Tumor MRI properties are scaled from normal tissue (x 1.15, 1.30, 1.40, 1.30), not measured.
- Thermal tissue properties are approximate literature values.
- Skull is not modeled (no signal in the phantom); heat equation uses the soft tissues only.
- Field error amplitude (20 Hz), drift rate (0.02 Hz/s) and breathing amplitude (2 mm) are chosen values.
- `fine` simulator: temperature and motion change every 4 lines (0.12 s) during an image; the
  baseline (frame 0) is acquired before heating starts. Other simulators: temperature constant
  during one image (frame k sees `temp_true[k]`).
- `fine` simulator: the tissue steady state comes from one Bloch voxel at zero off-resonance;
  off-resonance during the readout is exact, its small effect on the steady state is not modeled.
- Heat model and recon use the 2 mm phantom (`phantom.npz`); only the scanner sees the 0.5 mm brain.
- Simulators: one spin column of 256 isochromats per 2 mm voxel; the Python Bloch simulator
  uses an instantaneous (hard) RF pulse, so the slice profile is not modeled (Koma models it).
- PRF coefficient: -0.01 ppm/degC (the paper reports -0.009 to -0.01).
- 1.5 T comparison: SNR proportional to B0 (SNR 25 at 1.5 T vs 50 at 3 T) is an assumption; the
  1.5 T tissue values are the KomaMRI defaults.
- No fat or tissue-property changes during coagulation are modeled in the heat equation.

## Reference

V. Rieke, K. Butts Pauly, "MR thermometry," J. Magn. Reson. Imaging 27(2):376-390, 2008.
