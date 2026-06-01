import os
import yaml
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import Counter
from typing import Dict, Tuple

from TMM import optical_calculator as oc
from TMM.optical_calculator import (
    calculate_optical_properties_batch,
    calculate_absorption,
)

torch.set_default_dtype(torch.double)


# ======================================
# 基础工具函数
# ======================================

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_target_profile(wl: np.ndarray, bands) -> np.ndarray:
    target = np.zeros_like(wl, dtype=float)
    for s, e, v in bands:
        mask = (wl >= s) & (wl <= e)
        target[mask] = v
    return target


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def visualize_spectrum(wl, A, target, out_path, loss_value):
    plt.figure(figsize=(8, 4))
    plt.plot(wl, A, label="Best absorption", lw=2)
    plt.plot(wl, target, "--", label="Target", lw=2)
    plt.xlabel("Wavelength (μm)")
    plt.ylabel("Absorption")
    plt.title(f"Best Loss = {loss_value:.6f}")
    plt.grid(alpha=0.3)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_population_gpu(
    X_t,
    cfg,
    materials,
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
    全链路 GPU 评估：材料索引→折射率堆叠→TMM→loss 都在 GPU，最后仅返回 score 到 CPU。
    struct_counter: Counter，用于统计重复结构（材料相同、厚度按容差分桶）
    tol_rel: 相对厚度容差（例如 0.01 = 1%）
    tol_abs: 绝对厚度容差下限（微米），至少 0.01um
    """
    device = X_t.device
    pop = X_t.size(0)
    batch_size = int(cfg["batch_size"])
    num_layers = cfg["num_layers"]
    base_cfg = cfg.get("base_layer", {})
    base_material = base_cfg.get("material", None)
    base_thickness = float(base_cfg.get("thickness_um", 0.0))

    # 预备波长、目标谱、焦点掩码（GPU）
    wavelengths, k = oc._get_wavelength_grid(tuple(cfg["wavelength_range"]), int(cfg["num_wavelengths"]))
    wl_len = len(wavelengths)
    k_tensor = torch.tensor(k, dtype=torch.float32, device=device)

    if target_wl is None:
        target_wl = wavelengths
        target_profile = build_target_profile(wavelengths, [tuple(b) for b in cfg["target_bands"]])
    target_profile_t = torch.tensor(target_profile, dtype=torch.float32, device=device)

    fr = cfg.get("focus_range", None)
    if fr:
        low, high = fr
        mask = (torch.tensor(wavelengths) >= low) & (torch.tensor(wavelengths) <= high)
        mask = mask.to(device)
    else:
        mask = None

    # 材料折射率查表 -> GPU
    material_ri = []
    for m in materials:
        ri = oc._get_material_refractive_index(m, cfg["database_path"], wavelengths)
        if ri is None:
            raise ValueError(f"缺少材料数据: {m}")
        material_ri.append(torch.tensor(ri, dtype=torch.complex128, device=device))
    material_lookup = torch.stack(material_ri, dim=0)  # (M, wl)

    if base_material is not None:
        base_ri = oc._get_material_refractive_index(base_material, cfg["database_path"], wavelengths)
        if base_ri is None:
            raise ValueError(f"缺少底层材料数据: {base_material}")
        base_n = torch.tensor(base_ri, dtype=torch.complex128, device=device).unsqueeze(0)  # (1, wl)
    else:
        base_n = None

    scores_all = torch.empty(pop, device=device)

    for start in range(0, pop, batch_size):
        end = min(start + batch_size, pop)
        batch = X_t[start:end]

        # 材料索引与厚度
        mat_ids = torch.clamp(torch.round(batch[:, :num_layers]), 0, len(materials) - 1).long()
        th = batch[:, num_layers:].to(torch.float32)
        th = torch.clamp(th, th_min, th_max)
        # 离散化厚度
        th = torch.round((th - th_min) / th_step) * th_step + th_min

        # 折射率堆叠: 空气 + 材料 + 底层(可选) + 空气 -> (B, L+2/3, wl)
        air_n = torch.ones((1, wl_len), dtype=torch.complex128, device=device)
        n_layers = material_lookup[mat_ids]  # (B, L, wl)

        n_segments = [air_n.expand(end - start, -1).unsqueeze(1), n_layers]
        if base_n is not None:
            n_segments.append(base_n.expand(end - start, -1).unsqueeze(1))
        n_segments.append(air_n.expand(end - start, -1).unsqueeze(1))
        n_full = torch.cat(n_segments, dim=1)

        # 厚度堆叠: (B, wl, L+2/3)
        zero_th = torch.zeros((end - start, 1), dtype=torch.float32, device=device)
        th_parts = [zero_th, th]
        if base_n is not None:
            base_th = torch.full((end - start, 1), base_thickness, dtype=torch.float32, device=device)
            th_parts.append(base_th)
        th_parts.append(torch.zeros_like(zero_th))
        th_full = torch.cat(th_parts, dim=1)
        th_full = th_full.to(torch.complex128)
        thicknesses_batch = th_full.unsqueeze(1).expand(-1, wl_len, -1)

        # TMM
        with torch.no_grad():
            R, T = oc.TMM_solver(thicknesses_batch, n_full, k_tensor, np.radians(cfg.get("incident_angle_deg", 0.0)), int(cfg.get("polarization", 0)))
        A = 1 - R - T  # (B, wl)

        if mask is not None:
            loss = ((A[:, mask] - target_profile_t[mask]) ** 2).mean(dim=1)
        else:
            loss = ((A - target_profile_t) ** 2).mean(dim=1)
        score = -loss
        scores_all[start:end] = score

        # 统计结构重复（在 CPU 上做哈希）
        if struct_counter is not None:
            mat_ids_cpu = mat_ids.detach().cpu().numpy()
            th_cpu = th.detach().cpu().numpy()
            # 离散步长 th_step，已在 th 上应用过，直接转为整数索引
            bucketed = np.round((th_cpu - th_min) / th_step).astype(int)
            for m_row, b_row in zip(mat_ids_cpu, bucketed):
                key = (tuple(m_row.tolist()), tuple(b_row.tolist()))
                struct_counter[key] += 1

    scores_cpu = scores_all.detach().cpu().numpy()
    return scores_cpu, target_wl, target_profile


# ======================================
# PSO 主函数（动态粒子数量 + 多进程 + GPU TMM）
# ======================================

def pso_optimize(config_path="PSO_lisan_config.yaml"):
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    np.random.seed(cfg["random_seed"])
    torch.manual_seed(cfg["random_seed"])

    materials = cfg["materials"]
    num_layers = cfg["num_layers"]
    base_cfg = cfg.get("base_layer", {})
    base_material = base_cfg.get("material", None)
    base_thickness = float(base_cfg.get("thickness_um", 0.0))
    dim = num_layers * 2  # 前 num_layers: 材料；后 num_layers: 厚度

    # PSO 参数
    pop_start = int(cfg["population_start"])
    pop_end = int(cfg["population_end"])
    iters = int(cfg["num_iterations"])
    w = float(cfg["w"])
    c1 = float(cfg["c1"])
    c2 = float(cfg["c2"])
    early_cfg = cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))

    th_min = float(cfg["thickness_continuous"]["min_um"])
    th_max = float(cfg["thickness_continuous"]["max_um"])
    # 离散厚度设置
    th_disc = cfg.get("thickness_discrete", {})
    th_disc_min = float(th_disc.get("min_um", th_min))
    th_disc_max = float(th_disc.get("max_um", th_max))
    th_disc_step = float(th_disc.get("step_um", 0.01))

    material_max = len(materials) - 1

    # 初始化最大种群（pop_start 粒子）
    X = torch.zeros((pop_start, dim), device=device)
    V = torch.zeros_like(X)

    # 初始化粒子位置（材料 + 厚度）
    X[:, :num_layers] = torch.rand((pop_start, num_layers), device=device) * material_max
    # 厚度离散化初始化
    th_init = th_disc_min + torch.rand((pop_start, num_layers), device=device) * (th_disc_max - th_disc_min)
    th_init = torch.round((th_init - th_disc_min) / th_disc_step) * th_disc_step + th_disc_min
    X[:, num_layers:] = th_init
    # 初始化速度
    V = torch.randn_like(X) * 0.1

    # 初始化个体最优
    Pbest = X.clone()
    Pbest_score = torch.full((pop_start,), -1e9, device=device)

    # 全局最优
    Gbest = None
    Gbest_score = -1e9

    target_wl = None
    target_profile = None
    struct_counter = Counter()
    repeat_series = []
    loss_series = []
    iter_series = []
    no_improve_count = 0

    pbar = tqdm(range(iters), desc="PSO Optimization", unit="iter")

    for it in pbar:
        # ===== 1. 动态调整当前种群大小（线性减少） =====
        if iters > 1:
            pop_current = int(
                pop_start - (pop_start - pop_end) * (it / (iters - 1))
            )
        else:
            pop_current = pop_start

        pop_current = max(pop_end, min(pop_start, pop_current))

        X = X[:pop_current]
        V = V[:pop_current]
        Pbest = Pbest[:pop_current]
        Pbest_score = Pbest_score[:pop_current]

        # ===== 2. 评估整代粒子（全 GPU 管道） =====
        scores, target_wl, target_profile = evaluate_population_gpu(
            X,
            cfg,
            materials,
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

        # ===== 3. 更新个体最优 =====
        better = scores_t > Pbest_score
        Pbest[better] = X[better]
        Pbest_score[better] = scores_t[better]

        # ===== 4. 更新全局最优 =====
        best_idx = scores_t.argmax().item()
        best_score = scores_t[best_idx].item()
        if best_score > Gbest_score:
            Gbest_score = best_score
            Gbest = X[best_idx].clone()
            no_improve_count = 0
        else:
            no_improve_count += 1

        pbar.set_postfix(best=f"{Gbest_score:.6f}", pop=pop_current)

        # ===== 5. PSO 更新位置与速度（GPU 上） =====
        r1 = torch.rand_like(X)
        r2 = torch.rand_like(X)
        V = w * V + c1 * r1 * (Pbest - X) + c2 * r2 * (Gbest - X)
        X = X + V

        # 范围约束
        X[:, :num_layers] = torch.clamp(X[:, :num_layers], 0, material_max)
        X[:, num_layers:] = torch.clamp(X[:, num_layers:], th_disc_min, th_disc_max)
        # 厚度离散化
        X[:, num_layers:] = torch.round((X[:, num_layers:] - th_disc_min) / th_disc_step) * th_disc_step + th_disc_min

        # 记录重复比例与最佳 loss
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

    # ======================================
    # 迭代结束：输出最优结构 & 画光谱
    # ======================================

    best = Gbest.detach().cpu().numpy()
    mat_ids = np.round(best[:num_layers]).astype(int)
    mat_ids = np.clip(mat_ids, 0, len(materials) - 1)
    th = best[num_layers:]

    layered_materials = [materials[m] for m in mat_ids]
    layered_thicknesses = th.tolist()
    if base_material:
        layered_materials.append(base_material)
        layered_thicknesses.append(base_thickness)

    print("\n===== PSO 最佳结构 =====")
    print("Materials (top -> bottom):", layered_materials)
    print("Thickness (μm):", layered_thicknesses)
    print("Best Score:", Gbest_score)

    # 用 TMM 重新计算最优结构的光谱
    best_config = {
        "materials": layered_materials,
        "thicknesses": layered_thicknesses,
        "database_path": cfg["database_path"],
    }

    wl, R_best, T_best = calculate_optical_properties_batch(
        [best_config],
        wavelength_range=tuple(cfg["wavelength_range"]),
        num_points=int(cfg["num_wavelengths"]),
        incident_angle=np.radians(cfg.get("incident_angle_deg", 0.0)),
        polarization=int(cfg.get("polarization", 0)),
        plot_results=False,
    )

    A_best = calculate_absorption(wl, R_best, T_best)
    A_best = np.asarray(A_best)
    if A_best.ndim == 2:
        A_curve = A_best[0]
    else:
        A_curve = A_best.reshape(-1)

    if target_profile is None:
        target_profile = build_target_profile(
            wl,
            [tuple(b) for b in cfg["target_bands"]],
        )

    if cfg.get("visualization", {}).get("enabled", False):
        out_dir = cfg["visualization"].get("output_dir", "./outputs_pso")
        ensure_dir(out_dir)

        fig_path = os.path.join(out_dir, "pso_best_spectrum.png")
        visualize_spectrum(
            wl,
            A_curve,
            target_profile,
            fig_path,
            loss_value=-Gbest_score,
        )
        print(f"Saved best spectrum to: {fig_path}")

    # 重复统计可视化
    total_evals = sum(struct_counter.values())
    unique_structs = len(struct_counter)
    repeat_ratio = 1.0 - unique_structs / total_evals if total_evals > 0 else 0.0
    print(f"\nTotal evaluations: {total_evals}")
    print(f"Unique structures: {unique_structs}")
    print(f"Repeat ratio: {repeat_ratio:.4f}")

    if cfg.get("visualization", {}).get("enabled", False):
        out_dir = cfg["visualization"].get("output_dir", "./outputs_pso")
        ensure_dir(out_dir)
        # Top-10 重复结构
        top_k = struct_counter.most_common(10)
        labels = [f"#{i+1}" for i in range(len(top_k))]
        counts = [c for _, c in top_k]
        plt.figure(figsize=(6, 4))
        plt.bar(labels, counts)
        plt.ylabel("Count")
        plt.title(f"Top-{len(top_k)} repeated structures")
        plt.tight_layout()
        repeat_fig = os.path.join(out_dir, "pso_repeats_top.png")
        plt.savefig(repeat_fig, dpi=200)
        plt.close()

        # 饼图：唯一 vs 重复
        plt.figure(figsize=(4, 4))
        plt.pie(
            [unique_structs, total_evals - unique_structs],
            labels=["Unique", "Repeated"],
            autopct="%1.1f%%",
            colors=["#66c2a5", "#fc8d62"],
        )
        plt.title("Repeat ratio")
        plt.tight_layout()
        pie_path = os.path.join(out_dir, "pso_repeats_pie.png")
        plt.savefig(pie_path, dpi=200)
        plt.close()
        print(f"Saved repeat stats to: {repeat_fig}, {pie_path}")

        # 重复率与最佳loss随迭代的变化（双Y轴）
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
            curve_path = os.path.join(out_dir, "pso_repeat_loss_curve.png")
            plt.savefig(curve_path, dpi=200)
            plt.close()
            print(f"Saved repeat/loss curve to: {curve_path}")

    return best, Gbest_score


if __name__ == "__main__":
    # Windows 上多进程必须放在 main 保护下
    pso_optimize("PSO_lisan_config.yaml")
