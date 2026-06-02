import os
import yaml
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import Counter

from TMM import optical_calculator as oc
from TMM.optical_calculator import (
    interpolate_refractive_index,
    load_material_data,
)
from lorentz_target import build_lorentz_target, lorentzian_profile

torch.set_default_dtype(torch.double)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def visualize_spectrum(wl, A, target, out_path, loss_value):
    plt.figure(figsize=(8, 4))
    plt.plot(wl, A, label="Best absorption", lw=2)
    plt.plot(wl, target, "--", label="Target (Lorentz)", lw=2)
    plt.xlabel("Wavelength (um)")
    plt.ylabel("Absorption")
    plt.title(f"Best Loss = {loss_value:.6f}")
    plt.grid(alpha=0.3)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def build_alternating_materials(materials, num_layers):
    if len(materials) != 2:
        raise ValueError("materials must contain exactly two items for alternating layers")
    return [materials[i % 2] for i in range(num_layers)]


def build_layer_materials_from_config(cfg):
    stack_cfg = cfg.get("material_stack")
    if not stack_cfg:
        return build_alternating_materials(cfg["materials"], int(cfg["num_layers"]))

    mode = stack_cfg.get("mode", "alternating")
    if mode == "fixed":
        layers = [str(m) for m in stack_cfg.get("layers", [])]
        if not layers:
            raise ValueError("material_stack.layers must contain at least one material")
        return layers

    if mode == "alternating":
        materials = stack_cfg.get("materials", cfg.get("materials", []))
        num_layers = int(stack_cfg.get("num_layers", cfg.get("num_layers", 0)))
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0 for alternating material stack")
        return build_alternating_materials(materials, num_layers)

    if mode == "random":
        materials = stack_cfg.get("materials", cfg.get("materials", []))
        num_layers = int(stack_cfg.get("num_layers", cfg.get("num_layers", 0)))
        if not materials:
            raise ValueError("material_stack.materials or top-level materials must not be empty")
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0 for random material stack")
        seed = int(stack_cfg.get("random_seed", cfg.get("random_seed", 0)))
        rng = np.random.default_rng(seed)
        return [str(m) for m in rng.choice(materials, size=num_layers, replace=True).tolist()]

    raise ValueError(f"Unsupported material_stack.mode: {mode}")


def get_lorentz_peaks(lorentz_cfg):
    if "peaks" in lorentz_cfg:
        peak_cfgs = lorentz_cfg["peaks"]
    else:
        peak_cfgs = [lorentz_cfg]

    peaks = []
    for peak in peak_cfgs:
        peaks.append(
            {
                "center_um": float(peak["center_um"]),
                "fwhm_um": float(peak["fwhm_um"]),
                "amplitude": float(peak.get("amplitude", 1.0)),
            }
        )
    if not peaks:
        raise ValueError("lorentz_target.peaks must contain at least one peak")
    return peaks


def build_target_from_config(wavelengths, cfg):
    lorentz_cfg = cfg["lorentz_target"]
    return build_lorentz_target(
        wavelengths,
        peaks=get_lorentz_peaks(lorentz_cfg),
        combine=lorentz_cfg.get("combine", "max"),
        clip=bool(lorentz_cfg.get("clip", True)),
    )


def build_weight_from_config(wavelengths, cfg):
    center_weight_cfg = cfg.get("center_weight", {})
    if not center_weight_cfg.get("enabled", False):
        return None

    lorentz_peaks = get_lorentz_peaks(cfg["lorentz_target"])
    if "peaks" in center_weight_cfg:
        weight_peaks = get_lorentz_peaks(center_weight_cfg)
    elif "center_um" in center_weight_cfg or "fwhm_um" in center_weight_cfg:
        first_peak = lorentz_peaks[0]
        weight_peaks = [
            {
                "center_um": float(center_weight_cfg.get("center_um", first_peak["center_um"])),
                "fwhm_um": float(center_weight_cfg.get("fwhm_um", first_peak["fwhm_um"])),
                "amplitude": float(center_weight_cfg.get("amplitude", 1.0)),
            }
        ]
    else:
        weight_peaks = lorentz_peaks

    factor = float(center_weight_cfg.get("factor", 1.0))
    min_weight = float(center_weight_cfg.get("min_weight", 1e-6))
    if factor <= 0:
        return np.ones_like(wavelengths, dtype=float)

    profiles = []
    for peak in weight_peaks:
        if peak["fwhm_um"] > 0:
            profiles.append(
                peak["amplitude"]
                * lorentzian_profile(wavelengths, peak["center_um"], peak["fwhm_um"])
            )
    if not profiles:
        return np.ones_like(wavelengths, dtype=float)

    stacked = np.stack(profiles, axis=0)
    combine = center_weight_cfg.get("combine", "sum")
    if combine == "max":
        peak_weight = stacked.max(axis=0)
    elif combine in {"sum", "add"}:
        peak_weight = stacked.sum(axis=0)
    else:
        raise ValueError(f"Unsupported center_weight combine mode: {combine}")
    return min_weight + factor * peak_weight


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def build_wavelength_grid(cfg):
    wl_min, wl_max = map(float, cfg["wavelength_range"])
    sampling = cfg.get("wavelength_sampling", {})
    mode = sampling.get("mode", "uniform")
    if mode == "multi_center_dense":
        centers = sampling.get("centers_um", None)
        if centers is None:
            centers = [p["center_um"] for p in get_lorentz_peaks(cfg["lorentz_target"])]
        centers = [float(c) for c in centers]
        half_width = float(sampling.get("half_width_um", 0.0))
        points_peak = int(sampling.get("points_peak", sampling.get("points_center", 0)))
        points_background = int(sampling.get("points_background", 0))
        if half_width <= 0 or points_peak < 2 or points_background < 2 or not centers:
            wl, k = oc._get_wavelength_grid((wl_min, wl_max), int(cfg["num_wavelengths"]))
            return wl, k, False

        intervals = _merge_intervals(
            [
                (max(wl_min, center - half_width), min(wl_max, center + half_width))
                for center in centers
            ]
        )
        if not intervals:
            wl, k = oc._get_wavelength_grid((wl_min, wl_max), int(cfg["num_wavelengths"]))
            return wl, k, False

        spans = []
        cursor = wl_min
        gap_count = 0
        for start, end in intervals:
            if start > cursor:
                spans.append(("background", cursor, start))
                gap_count += 1
            spans.append(("peak", start, end))
            cursor = end
        if cursor < wl_max:
            spans.append(("background", cursor, wl_max))
            gap_count += 1

        background_points = max(2, points_background // max(gap_count, 1))
        parts = []
        for idx, (kind, start, end) in enumerate(spans):
            if end <= start:
                continue
            n_points = points_peak if kind == "peak" else background_points
            parts.append(np.linspace(start, end, n_points, endpoint=(idx == len(spans) - 1)))
        wavelengths = np.concatenate(parts)
        k = 2 * np.pi / wavelengths
        return wavelengths, k, True

    if mode != "center_dense":
        wl, k = oc._get_wavelength_grid((wl_min, wl_max), int(cfg["num_wavelengths"]))
        return wl, k, False

    center = float(sampling.get("center_um", (wl_min + wl_max) / 2))
    half_width = float(sampling.get("half_width_um", 0.0))
    points_center = int(sampling.get("points_center", 0))
    points_left = int(sampling.get("points_left", 0))
    points_right = int(sampling.get("points_right", 0))
    if half_width <= 0 or points_center < 2 or points_left < 1 or points_right < 1:
        wl, k = oc._get_wavelength_grid((wl_min, wl_max), int(cfg["num_wavelengths"]))
        return wl, k, False

    band_start = max(wl_min, center - half_width)
    band_end = min(wl_max, center + half_width)
    if band_end <= band_start:
        wl, k = oc._get_wavelength_grid((wl_min, wl_max), int(cfg["num_wavelengths"]))
        return wl, k, False

    parts = []
    if band_start > wl_min:
        parts.append(np.linspace(wl_min, band_start, points_left, endpoint=False))
    center_endpoint = band_end >= wl_max
    parts.append(np.linspace(band_start, band_end, points_center, endpoint=center_endpoint))
    if band_end < wl_max:
        parts.append(np.linspace(band_end, wl_max, points_right, endpoint=True))

    wavelengths = np.concatenate(parts) if parts else np.linspace(wl_min, wl_max, int(cfg["num_wavelengths"]))
    k = 2 * np.pi / wavelengths
    return wavelengths, k, True


def get_material_refractive_index(material, database_path, wavelengths, use_cache=True):
    if use_cache:
        return oc._get_material_refractive_index(material, database_path, wavelengths)
    wl, n_real, n_imag = load_material_data(f"{material}.xlsx", database_path)
    if wl is None:
        return None
    return interpolate_refractive_index(wl, n_real, n_imag, wavelengths)


def compute_absorption_curve(
    layer_materials,
    thicknesses,
    base_material,
    base_thickness,
    wavelengths,
    k_tensor,
    cfg,
    device,
    use_cache,
):
    wl_len = len(wavelengths)
    material_ri = []
    for m in layer_materials:
        ri = get_material_refractive_index(m, cfg["database_path"], wavelengths, use_cache=use_cache)
        if ri is None:
            raise ValueError(f"missing material data: {m}")
        material_ri.append(torch.tensor(ri, dtype=torch.complex128, device=device))
    layer_n = torch.stack(material_ri, dim=0)

    if base_material is not None:
        base_ri = get_material_refractive_index(base_material, cfg["database_path"], wavelengths, use_cache=use_cache)
        if base_ri is None:
            raise ValueError(f"missing base material data: {base_material}")
        base_n = torch.tensor(base_ri, dtype=torch.complex128, device=device).unsqueeze(0)
    else:
        base_n = None

    air_n = torch.ones((1, wl_len), dtype=torch.complex128, device=device)
    n_layers = layer_n.unsqueeze(0)
    n_segments = [air_n.unsqueeze(1), n_layers]
    if base_n is not None:
        n_segments.append(base_n.unsqueeze(1))
    n_segments.append(air_n.unsqueeze(1))
    n_full = torch.cat(n_segments, dim=1)

    th = torch.tensor(thicknesses, dtype=torch.float32, device=device).unsqueeze(0)
    zero_th = torch.zeros((1, 1), dtype=torch.float32, device=device)
    th_parts = [zero_th, th]
    if base_n is not None:
        base_th = torch.full((1, 1), float(base_thickness), dtype=torch.float32, device=device)
        th_parts.append(base_th)
    th_parts.append(torch.zeros_like(zero_th))
    th_full = torch.cat(th_parts, dim=1).to(torch.complex128)
    thicknesses_batch = th_full.unsqueeze(1).expand(-1, wl_len, -1)

    with torch.no_grad():
        R, T = oc.TMM_solver(
            thicknesses_batch,
            n_full,
            k_tensor,
            np.radians(cfg.get("incident_angle_deg", 0.0)),
            int(cfg.get("polarization", 0)),
        )
    A = 1 - R - T
    A = A.detach().cpu().numpy()
    return A[0] if A.ndim == 2 else A.reshape(-1)


def evaluate_population_gpu(
    X_t,
    cfg,
    layer_materials,
    target_wl,
    target_profile,
    struct_counter: Counter = None,
    tol_rel: float = 0.01,
    tol_abs: float = 0.01,
    th_step: float = 0.01,
    th_min: float = 0.0,
    th_max: float = 1e9,
):
    """
    GPU evaluation: alternating material stack -> TMM -> loss.
    """
    device = X_t.device
    pop = X_t.size(0)
    batch_size = int(cfg["batch_size"])
    num_layers = len(layer_materials)
    base_cfg = cfg.get("base_layer", {})
    base_material = base_cfg.get("material", None)
    base_thickness = float(base_cfg.get("thickness_um", 0.0))

    wavelengths, k, nonuniform = build_wavelength_grid(cfg)
    wl_len = len(wavelengths)
    k_tensor = torch.tensor(k, dtype=torch.float32, device=device)
    use_cache = not nonuniform

    if target_wl is None:
        target_wl = wavelengths
        target_profile = build_target_from_config(wavelengths, cfg)
    target_profile_t = torch.tensor(target_profile, dtype=torch.float32, device=device)
    w_np = build_weight_from_config(wavelengths, cfg)
    if w_np is not None:
        weights_t = torch.tensor(w_np, dtype=torch.float32, device=device)
    else:
        weights_t = None

    fr = cfg.get("focus_range", None)
    if fr:
        low, high = fr
        mask = (torch.tensor(wavelengths) >= low) & (torch.tensor(wavelengths) <= high)
        mask = mask.to(device)
    else:
        mask = None

    material_ri = []
    for m in layer_materials:
        ri = get_material_refractive_index(m, cfg["database_path"], wavelengths, use_cache=use_cache)
        if ri is None:
            raise ValueError(f"missing material data: {m}")
        material_ri.append(torch.tensor(ri, dtype=torch.complex128, device=device))
    layer_n = torch.stack(material_ri, dim=0)

    if base_material is not None:
        base_ri = get_material_refractive_index(base_material, cfg["database_path"], wavelengths, use_cache=use_cache)
        if base_ri is None:
            raise ValueError(f"missing base material data: {base_material}")
        base_n = torch.tensor(base_ri, dtype=torch.complex128, device=device).unsqueeze(0)
    else:
        base_n = None

    scores_all = torch.empty(pop, device=device)

    for start in range(0, pop, batch_size):
        end = min(start + batch_size, pop)
        batch = X_t[start:end]

        th = batch[:, :num_layers].to(torch.float32)
        th = torch.clamp(th, th_min, th_max)
        th = torch.round((th - th_min) / th_step) * th_step + th_min

        air_n = torch.ones((1, wl_len), dtype=torch.complex128, device=device)
        n_layers = layer_n.unsqueeze(0).expand(end - start, -1, -1)

        n_segments = [air_n.expand(end - start, -1).unsqueeze(1), n_layers]
        if base_n is not None:
            n_segments.append(base_n.expand(end - start, -1).unsqueeze(1))
        n_segments.append(air_n.expand(end - start, -1).unsqueeze(1))
        n_full = torch.cat(n_segments, dim=1)

        zero_th = torch.zeros((end - start, 1), dtype=torch.float32, device=device)
        th_parts = [zero_th, th]
        if base_n is not None:
            base_th = torch.full((end - start, 1), base_thickness, dtype=torch.float32, device=device)
            th_parts.append(base_th)
        th_parts.append(torch.zeros_like(zero_th))
        th_full = torch.cat(th_parts, dim=1)
        th_full = th_full.to(torch.complex128)
        thicknesses_batch = th_full.unsqueeze(1).expand(-1, wl_len, -1)

        with torch.no_grad():
            R, T = oc.TMM_solver(
                thicknesses_batch,
                n_full,
                k_tensor,
                np.radians(cfg.get("incident_angle_deg", 0.0)),
                int(cfg.get("polarization", 0)),
            )
        A = 1 - R - T

        if mask is not None:
            diff2 = (A[:, mask] - target_profile_t[mask]) ** 2
            if weights_t is None:
                loss = diff2.mean(dim=1)
            else:
                w_use = weights_t[mask]
                loss = (diff2 * w_use).sum(dim=1) / w_use.sum()
        else:
            diff2 = (A - target_profile_t) ** 2
            if weights_t is None:
                loss = diff2.mean(dim=1)
            else:
                loss = (diff2 * weights_t).sum(dim=1) / weights_t.sum()
        score = -loss
        scores_all[start:end] = score

        if struct_counter is not None:
            th_cpu = th.detach().cpu().numpy()
            bucketed = np.round((th_cpu - th_min) / th_step).astype(int)
            for b_row in bucketed:
                key = tuple(b_row.tolist())
                struct_counter[key] += 1

    scores_cpu = scores_all.detach().cpu().numpy()
    return scores_cpu, target_wl, target_profile


def pso_optimize(config_path="PSO_lorentz_config.yaml"):
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    np.random.seed(cfg["random_seed"])
    torch.manual_seed(cfg["random_seed"])

    layer_materials = build_layer_materials_from_config(cfg)
    num_layers = len(layer_materials)
    base_cfg = cfg.get("base_layer", {})
    base_material = base_cfg.get("material", None)
    base_thickness = float(base_cfg.get("thickness_um", 0.0))
    dim = num_layers

    pop_start = int(cfg["population_start"])
    pop_end = int(cfg["population_end"])
    iters = int(cfg["num_iterations"])
    w = float(cfg["w"])
    c1 = float(cfg["c1"])
    c2 = float(cfg["c2"])
    early_cfg = cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))

    th_disc = cfg.get("thickness_discrete")
    if not th_disc:
        raise ValueError("thickness_discrete is required for discrete thickness optimization")
    th_disc_min = float(th_disc.get("min_um", 0.0))
    th_disc_max = float(th_disc.get("max_um", 0.0))
    th_disc_step = float(th_disc.get("step_um", 0.01))
    if th_disc_max <= th_disc_min:
        raise ValueError("thickness_discrete max_um must be greater than min_um")

    X = torch.zeros((pop_start, dim), device=device)
    V = torch.zeros_like(X)

    th_init = th_disc_min + torch.rand((pop_start, num_layers), device=device) * (th_disc_max - th_disc_min)
    th_init = torch.round((th_init - th_disc_min) / th_disc_step) * th_disc_step + th_disc_min
    X[:, :num_layers] = th_init
    V = torch.randn_like(X) * 0.1

    Pbest = X.clone()
    Pbest_score = torch.full((pop_start,), -1e9, device=device)

    Gbest = None
    Gbest_score = -1e9

    target_wl = None
    target_profile = None
    struct_counter = Counter()
    repeat_series = []
    loss_series = []
    iter_series = []
    no_improve_count = 0
    vis_cfg = cfg.get("visualization", {})
    vis_enabled = bool(vis_cfg.get("enabled", False))
    out_dir = vis_cfg.get("output_dir", "./outputs_pso_lorentz")
    if vis_enabled:
        ensure_dir(out_dir)
        per_iter_txt = os.path.join(out_dir, "pso_lorentz_best_per_iter.txt")
        with open(per_iter_txt, "w", encoding="utf-8") as f:
            f.write("iter,best_score,materials,thickness_um\n")

    pbar = tqdm(range(iters), desc="PSO Optimization", unit="iter")

    for it in pbar:
        if iters > 1:
            pop_current = int(pop_start - (pop_start - pop_end) * (it / (iters - 1)))
        else:
            pop_current = pop_start

        pop_current = max(pop_end, min(pop_start, pop_current))

        X = X[:pop_current]
        V = V[:pop_current]
        Pbest = Pbest[:pop_current]
        Pbest_score = Pbest_score[:pop_current]

        scores, target_wl, target_profile = evaluate_population_gpu(
            X,
            cfg,
            layer_materials,
            target_wl,
            target_profile,
            struct_counter=struct_counter,
            tol_rel=0.0,
            tol_abs=th_disc_step,
            th_step=th_disc_step,
            th_min=th_disc_min,
            th_max=th_disc_max,
        )

        scores_t = torch.tensor(scores, device=device)

        better = scores_t > Pbest_score
        Pbest[better] = X[better]
        Pbest_score[better] = scores_t[better]

        best_idx = scores_t.argmax().item()
        best_score = scores_t[best_idx].item()
        if best_score > Gbest_score:
            Gbest_score = best_score
            Gbest = X[best_idx].clone()
            no_improve_count = 0
        else:
            no_improve_count += 1

        pbar.set_postfix(best=f"{Gbest_score:.6f}", pop=pop_current)
        if vis_enabled:
            wavelengths, k, nonuniform = build_wavelength_grid(cfg)
            k_tensor = torch.tensor(k, dtype=torch.float32, device=device)
            use_cache = not nonuniform
            iter_best = X[best_idx].detach().cpu().numpy()
            iter_th = iter_best[:num_layers]
            iter_materials = list(layer_materials)
            iter_thicknesses = iter_th.tolist()
            if base_material:
                iter_materials.append(base_material)
                iter_thicknesses.append(base_thickness)
            A_curve = compute_absorption_curve(
                iter_materials[:num_layers],
                iter_th,
                base_material,
                base_thickness,
                wavelengths,
                k_tensor,
                cfg,
                device,
                use_cache=use_cache,
            )
            if target_profile is None:
                target_profile = build_target_from_config(wavelengths, cfg)
            fig_path = os.path.join(out_dir, "pso_lorentz_best_spectrum.png")
            visualize_spectrum(
                wavelengths,
                A_curve,
                target_profile,
                fig_path,
                loss_value=-best_score,
            )
            per_iter_txt = os.path.join(out_dir, "pso_lorentz_best_per_iter.txt")
            with open(per_iter_txt, "a", encoding="utf-8") as f:
                f.write(
                    f"{it + 1},{best_score},"
                    f"{'|'.join(iter_materials)},"
                    f"{'|'.join([f'{t:.6f}' for t in iter_thicknesses])}\n"
                )

        r1 = torch.rand_like(X)
        r2 = torch.rand_like(X)
        V = w * V + c1 * r1 * (Pbest - X) + c2 * r2 * (Gbest - X)
        X = X + V

        X[:, :num_layers] = torch.clamp(X[:, :num_layers], th_disc_min, th_disc_max)
        X[:, :num_layers] = (
            torch.round((X[:, :num_layers] - th_disc_min) / th_disc_step) * th_disc_step + th_disc_min
        )

        total_evals = sum(struct_counter.values())
        unique_structs = len(struct_counter)
        repeat_ratio = 1.0 - unique_structs / total_evals if total_evals > 0 else 0.0
        repeat_series.append(repeat_ratio)
        loss_series.append(-Gbest_score)
        iter_series.append(it + 1)

        if early_enabled and no_improve_count >= early_patience:
            pbar.write(
                f"Early stopping triggered at iteration {it + 1}: "
                f"no improvement for {early_patience} iterations."
            )
            break

    best = Gbest.detach().cpu().numpy()
    th = best[:num_layers]

    layered_materials = list(layer_materials)
    layered_thicknesses = th.tolist()
    if base_material:
        layered_materials.append(base_material)
        layered_thicknesses.append(base_thickness)

    print("\n===== PSO BEST RESULT =====")
    print("Materials (top -> bottom):", layered_materials)
    print("Thickness (um):", layered_thicknesses)
    print("Best Score:", Gbest_score)

    wavelengths, k, nonuniform = build_wavelength_grid(cfg)
    k_tensor = torch.tensor(k, dtype=torch.float32, device=device)
    use_cache = not nonuniform
    A_curve = compute_absorption_curve(
        layered_materials[:num_layers],
        th,
        base_material,
        base_thickness,
        wavelengths,
        k_tensor,
        cfg,
        device,
        use_cache=use_cache,
    )

    if target_profile is None:
        target_profile = build_target_from_config(wavelengths, cfg)

    if cfg.get("visualization", {}).get("enabled", False):
        out_dir = cfg["visualization"].get("output_dir", "./outputs_pso_lorentz")
        ensure_dir(out_dir)

        fig_path = os.path.join(out_dir, "pso_lorentz_best_spectrum.png")
        visualize_spectrum(wavelengths, A_curve, target_profile, fig_path, loss_value=-Gbest_score)
        print(f"Saved best spectrum to: {fig_path}")

    total_evals = sum(struct_counter.values())
    unique_structs = len(struct_counter)
    repeat_ratio = 1.0 - unique_structs / total_evals if total_evals > 0 else 0.0
    print(f"\nTotal evaluations: {total_evals}")
    print(f"Unique structures: {unique_structs}")
    print(f"Repeat ratio: {repeat_ratio:.4f}")

    if cfg.get("visualization", {}).get("enabled", False):
        out_dir = cfg["visualization"].get("output_dir", "./outputs_pso_lorentz")
        ensure_dir(out_dir)

        top_k = struct_counter.most_common(10)
        labels = [f"#{i+1}" for i in range(len(top_k))]
        counts = [c for _, c in top_k]
        plt.figure(figsize=(6, 4))
        plt.bar(labels, counts)
        plt.ylabel("Count")
        plt.title(f"Top-{len(top_k)} repeated structures")
        plt.tight_layout()
        repeat_fig = os.path.join(out_dir, "pso_lorentz_repeats_top.png")
        plt.savefig(repeat_fig, dpi=200)
        plt.close()

        plt.figure(figsize=(4, 4))
        plt.pie(
            [unique_structs, total_evals - unique_structs],
            labels=["Unique", "Repeated"],
            autopct="%1.1f%%",
            colors=["#66c2a5", "#fc8d62"],
        )
        plt.title("Repeat ratio")
        plt.tight_layout()
        pie_path = os.path.join(out_dir, "pso_lorentz_repeats_pie.png")
        plt.savefig(pie_path, dpi=200)
        plt.close()
        print(f"Saved repeat stats to: {repeat_fig}, {pie_path}")

        if len(iter_series) > 0:
            fig, ax1 = plt.subplots(figsize=(7, 4))
            ax2 = ax1.twinx()
            ax1.plot(iter_series, repeat_series, "C0-", label="Repeat ratio")
            ax2.plot(iter_series, loss_series, "C1-", label="Best loss")
            ax1.set_xlabel("Iteration")
            ax1.set_ylabel("Repeat ratio", color="C0")
            ax2.set_ylabel("Best loss", color="C1")
            ax1.tick_params(axis="y", labelcolor="C0")
            ax2.tick_params(axis="y", labelcolor="C1")
            ax1.set_ylim(0, 1)
            lines = ax1.get_lines() + ax2.get_lines()
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc="upper right")
            plt.tight_layout()
            curve_path = os.path.join(out_dir, "pso_lorentz_repeat_loss_curve.png")
            plt.savefig(curve_path, dpi=200)
            plt.close()
            print(f"Saved repeat/loss curve to: {curve_path}")

    return best, Gbest_score


if __name__ == "__main__":
    pso_optimize("PSO_lorentz_config.yaml")
