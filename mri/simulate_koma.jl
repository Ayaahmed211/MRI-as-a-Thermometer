# ==============================================================================
# KomaMRI Scanner Simulation Engine for PRF Thermometry (Member 3)
# ==============================================================================
# Simulates the PyPulseq spoiled GRE sequence using KomaMRI.jl.
#
# Reads:
#   - gre_sequence.seq (from PyPulseq)
#   - phantom.npz (virtual brain phantom)
#   - temp_true.npy, t.npy (ground-truth thermal maps from Block 2)
#
# Computes:
#   - True PRF shift on water spins only (excluding fat)
#   - Static B0, drift, and chemical shift
#   - Bloch simulation with KomaMRI.simulate(obj, seq, sys)
#   - Raw complex k-space (103 x 86) and reconstructed complex images
#
# Usage:
#   julia --project=. mri/simulate_koma.jl configs/baseline.yaml
# ==============================================================================

using KomaMRI
using NPZ
using HDF5
using YAML
using FFTW

function hz_per_degC(B0::Float64, alpha_ppm::Float64=-0.01)
    return alpha_ppm * 1e-6 * 42.58e6 * B0
end

function resolve_path(base_dir::String, p::String)
    if isfile(p) || isdir(p)
        return p
    end
    candidate = joinpath(base_dir, p)
    if isfile(candidate) || isdir(candidate)
        return candidate
    end
    return p
end

function run_koma_simulation(config_path::String)
    println("======================================================================")
    println("  Running KomaMRI.jl Scanner Simulation")
    println("======================================================================")
    
    script_dir = @__DIR__
    project_dir = dirname(script_dir)
    resolved_cfg = resolve_path(project_dir, config_path)
    println("Configuration: ", resolved_cfg)
    cfg = YAML.load_file(resolved_cfg)

    exp_name = string(cfg["name"])
    results_dir = joinpath(project_dir, "results", exp_name)
    mkpath(results_dir)

    seq_path = joinpath(results_dir, "gre_sequence.seq")
    if !isfile(seq_path)
        seq_path = joinpath(script_dir, "gre_sequence.seq")
    end
    if !isfile(seq_path)
        error("Sequence file not found at $(seq_path). Run gre_sequence.py first.")
    end

    println("Loading PyPulseq sequence: ", seq_path)
    seq = read_seq(seq_path)
    println("Sequence blocks: ", length(seq))

    # Load phantom
    phantom_file = resolve_path(project_dir, string(cfg["phantom"]))
    println("Loading phantom: ", phantom_file)
    ph = npzread(phantom_file)

    valid = ph["valid"]
    PD = ph["PD"]
    T1 = ph["T1"]
    T2 = ph["T2"]
    T2s = ph["T2s"]
    fat_mask = haskey(ph, "fat_mask") ? ph["fat_mask"] : falses(size(valid))
    dw_base = haskey(ph, "dw") ? ph["dw"] : zeros(Float64, size(valid))

    Ny, Nx = size(valid)
    valid_idx = findall(valid .== true)
    Nspins = length(valid_idx)
    println("Grid: $(Ny) x $(Nx) | Simulated spins: $(Nspins)")

    # Spin spatial coordinates ON THE SCANNER GRID.
    # The sequence samples the centered DFT grid (ky = (i - Ny÷2)·Δky, kx = (m - Nx÷2)·Δkx),
    # so image pixel [r, c] (1-based) is at y = (r-1 - Ny÷2)·dy, x = (c-1 - Nx÷2)·dx.
    # The phantom's own x_axis / y_axis put 0 at a different pixel (index 42 / 49
    # instead of 43 / 51), which shifted the Koma image by 1-2 pixels relative to the
    # true temperature map. Using the grid keeps every pixel aligned with temp_true.
    seq_cfg = cfg["sequence"]
    dx = Float64(get(seq_cfg, "fov_x_mm", 172.0)) * 1e-3 / Nx
    dy = Float64(get(seq_cfg, "fov_y_mm", 206.0)) * 1e-3 / Ny
    X0 = [Float64((ci[2] - 1 - Nx ÷ 2) * dx) for ci in valid_idx]
    Y0 = [Float64((ci[1] - 1 - Ny ÷ 2) * dy) for ci in valid_idx]

    # SPINS THROUGH THE SLICE. Spoiling works by dephasing the spins inside a voxel:
    # the slice spoiler gives a spin at height z the phase 2π·(4 / thickness)·z, so
    # spins spread across the slice cancel each other. With one spin per voxel at
    # z = 0 (the old setup) nothing cancels, the transverse magnetization of earlier
    # TRs survives and the image is ghosted. Each voxel now holds `nz` spins evenly
    # spread over the slice thickness, each with 1/nz of the proton density.
    # 256 needed: with 64 or 128 long-T2 tissue (CSF, GM) shows phase errors of 1-4 degC
    # when the off-resonance changes over the whole image (drift); 256 -> < 0.25 degC.
    nz = Int(get(cfg, "spins_per_voxel", 256))
    thk = Float64(get(seq_cfg, "slice_thickness_mm", 5.0)) * 1e-3
    z_off = [((j - 0.5) / nz - 0.5) * thk for j in 1:nz]
    X = repeat(X0, inner=nz)
    Y = repeat(Y0, inner=nz)
    Z = repeat(z_off, outer=Nspins)
    println("Spins per voxel: $(nz) | total spins: $(length(X))")

    rho = repeat([Float64(PD[ci]) for ci in valid_idx] ./ nz, inner=nz)
    t1_vals = repeat([Float64(T1[ci]) for ci in valid_idx], inner=nz)
    t2_vals = repeat([Float64(T2[ci]) for ci in valid_idx], inner=nz)
    t2s_vals = repeat([Float64(T2s[ci]) for ci in valid_idx], inner=nz)

    # Load ground-truth temperature
    temp_file = joinpath(results_dir, "temp_true.npy")
    t_file = joinpath(results_dir, "t.npy")
    if !isfile(temp_file) || !isfile(t_file)
        error("Ground truth temperature files missing in $(results_dir).")
    end

    temp_true = npzread(temp_file) # shape: (N_frames, Ny, Nx)
    t_true = npzread(t_file)       # shape: (N_frames,)
    N_frames = length(t_true)
    println("Total dynamic frames: ", N_frames)

    B0 = Float64(get(cfg, "field_T", 3.0))
    scale_hz = hz_per_degC(B0)
    sys = Scanner()

    scan_cfg = get(cfg, "scan", Dict())
    motion_enabled = Bool(get(scan_cfg, "motion", false))
    motion_amp_mm = Float64(get(scan_cfg, "motion_amp_mm", 2.0))
    breathing_period_s = Float64(get(scan_cfg, "breathing_period_s", 4.0))

    b0_inhom = Bool(get(scan_cfg, "b0_inhomogeneity", false))
    drift_rate = Float64(get(scan_cfg, "b0_drift_hz_per_s", 0.0))

    # Static B0 map
    static_b0_file = joinpath(results_dir, "static_b0.npy")
    static_b0 = (b0_inhom && isfile(static_b0_file)) ? npzread(static_b0_file) : zeros(Float64, Ny, Nx)

    # Pre-allocate k-space and reconstructed images
    kspace_all = zeros(ComplexF64, N_frames, Ny, Nx)
    images_all = zeros(ComplexF64, N_frames, Ny, Nx)
    df_heat_all = zeros(Float64, N_frames, Ny, Nx)

    println("\nSimulating frames using KomaMRI.simulate...")

    for k in 1:N_frames
        t_k = t_true[k]
        
        # Frame temperature
        T_frame = (k == 1) ? fill(37.0, Ny, Nx) : temp_true[k, :, :]
        delta_T = T_frame .- 37.0

        # PRF frequency shift (water only, fat excluded)
        df_heat = zeros(Float64, Ny, Nx)
        for ci in valid_idx
            if !fat_mask[ci]
                df_heat[ci] = scale_hz * delta_T[ci]
            end
        end
        df_heat_all[k, :, :] = df_heat

        # Drift at t_k
        drift_hz = drift_rate * t_k

        # Total off-resonance Δw in rad/s: dw_base + 2π * (df_heat + static_b0 + drift)
        dw_vox = [Float64(dw_base[ci] + 2π * (df_heat[ci] + static_b0[ci] + drift_hz)) for ci in valid_idx]
        dw_spins = repeat(dw_vox, inner=nz)

        # Breathing displacement (Y-axis shift)
        dy_m = motion_enabled ? (motion_amp_mm * sin(2π * t_k / breathing_period_s) * 1e-3) : 0.0
        Y_k = Y .+ dy_m

        # Construct frame Phantom
        obj = Phantom(
            x = X,
            y = Y_k,
            z = Z,
            ρ = rho,
            T1 = t1_vals,
            T2 = t2_vals,
            T2s = t2s_vals,
            Δw = dw_spins
        )

        # Simulate with KomaMRI Bloch engine
        print("  Simulating frame $(k)/$(N_frames) (t = $(t_k) s)... ")
        t0 = time()
        raw = simulate(obj, seq, sys)
        t_sim = time() - t0
        println("Done in $(round(t_sim, digits=1)) s")

        # Extract Cartesian k-space matrix
        kspace_frame = zeros(ComplexF64, Ny, Nx)
        for i in 1:Ny
            kspace_frame[i, :] = raw.profiles[i].data[:, 1]
        end
        kspace_all[k, :, :] = kspace_frame

        # Image reconstruction: centered k-space -> image (same as mri/kspace.py)
        img_frame = fftshift(ifft(ifftshift(kspace_frame))) .* sqrt(Ny * Nx)
        images_all[k, :, :] = img_frame
    end

    # Save to HDF5 (kspace.h5) with Python/C-order (N_frames, Ny, Nx)
    out_h5 = joinpath(results_dir, "kspace.h5")
    println("\nSaving simulated k-space to: ", out_h5)
    kspace_h5 = permutedims(kspace_all, (3, 2, 1))
    h5open(out_h5, "w") do file
        file["kspace"] = kspace_h5
        file["kspace_clean"] = kspace_h5
        file["t"] = t_true
        file["B0"] = B0
        file["TE"] = Float64(get(cfg["sequence"], "TE_ms", 20.0)) * 1e-3
        file["TR"] = Float64(get(cfg["sequence"], "TR_ms", 30.0)) * 1e-3
        file["flip_angle"] = Float64(get(cfg["sequence"], "flip_deg", 20.0))
        file["matrix"] = [Ny, Nx]
        file["fov"] = [Float64(get(cfg["sequence"], "fov_y_mm", 206.0)) * 1e-3, Float64(get(cfg["sequence"], "fov_x_mm", 172.0)) * 1e-3]
        attrs(file)["simulator"] = "KomaMRI.jl (Bloch)"
        attrs(file)["B0_T"] = B0
        attrs(file)["TE_s"] = Float64(get(cfg["sequence"], "TE_ms", 20.0)) * 1e-3
        attrs(file)["TR_s"] = Float64(get(cfg["sequence"], "TR_ms", 30.0)) * 1e-3
        attrs(file)["flip_deg"] = Float64(get(cfg["sequence"], "flip_deg", 20.0))
        attrs(file)["kspace_convention"] = "centered (DC at [Ny//2, Nx//2]); image = mri.kspace.kspace_to_image(kspace)"
    end

    # Save NumPy deliverables
    npzwrite(joinpath(results_dir, "mri_images.npy"), images_all)
    npzwrite(joinpath(results_dir, "mri_magnitude.npy"), abs.(images_all))
    npzwrite(joinpath(results_dir, "mri_phase.npy"), angle.(images_all))
    npzwrite(joinpath(results_dir, "frequency_shift.npy"), df_heat_all)

    println("All KomaMRI outputs saved successfully in: ", results_dir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg_file = length(ARGS) >= 1 ? ARGS[1] : "configs/baseline.yaml"
    run_koma_simulation(cfg_file)
end
