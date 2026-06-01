import os
import numpy as np
import torch
import matplotlib.pyplot as plt

try:
    from .TMM import TMM_solver
except ImportError:
    from TMM.TMM import TMM_solver

# 全局缓存，避免重复读取/插值/生成波长网格
_material_cache = {}
_wavelength_cache = {}


def load_material_data(filename, database_path="../database/"):
    """
    从 Excel 文件加载材料数据
    格式: 波长(微米) 实部折射率 虚部折射率
    """
    try:
        import pandas as pd

        possible_paths = [
            database_path,
            "./database/",
            "../database/",
            "../../database/",
            os.path.join(os.path.dirname(__file__), "..", "database"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "database"),
        ]

        file_path = None
        for path in possible_paths:
            test_path = os.path.join(path, filename)
            if os.path.exists(test_path):
                file_path = test_path
                break

        if file_path is None:
            print(f"Could not find {filename} in any of the expected locations")
            return None, None, None

        df = pd.read_excel(file_path)
        wavelengths = df.iloc[:, 0].values
        n_real = df.iloc[:, 1].values
        n_imag = df.iloc[:, 2].values
        return wavelengths, n_real, n_imag
    except Exception as e:
        print(f"Cannot load material data {filename}: {e}")
        return None, None, None


def interpolate_refractive_index(wavelengths, n_real, n_imag, target_wavelengths):
    """
    插值折射率数据
    """
    from scipy.interpolate import interp1d

    n_real_interp = interp1d(wavelengths, n_real, kind="linear", bounds_error=False, fill_value="extrapolate")
    n_imag_interp = interp1d(wavelengths, n_imag, kind="linear", bounds_error=False, fill_value="extrapolate")

    n_real_interpolated = n_real_interp(target_wavelengths)
    n_imag_interpolated = n_imag_interp(target_wavelengths)
    refractive_indices = n_real_interpolated + 1j * n_imag_interpolated
    return refractive_indices


def _get_wavelength_grid(wavelength_range, num_points):
    key = (float(wavelength_range[0]), float(wavelength_range[1]), int(num_points))
    if key not in _wavelength_cache:
        wl = np.linspace(wavelength_range[0], wavelength_range[1], num_points)
        k = 2 * np.pi / wl
        _wavelength_cache[key] = (wl, k)
    return _wavelength_cache[key]


def _get_material_refractive_index(material, database_path, wavelengths):
    key = (database_path, material, float(wavelengths[0]), float(wavelengths[-1]), len(wavelengths))
    if key in _material_cache:
        return _material_cache[key]

    wl, n_real, n_imag = load_material_data(f"{material}.xlsx", database_path)
    if wl is None:
        return None
    ri = interpolate_refractive_index(wl, n_real, n_imag, wavelengths)
    _material_cache[key] = ri
    return ri


def calculate_optical_properties_batch(
    structure_configs,
    wavelength_range=(2, 15),
    num_points=1000,
    incident_angle=0.0,
    polarization=0,
    plot_results=False,
    device=None,
):
    """
    批量计算多层结构的反射率和透射率（GPU并行处理）
    注意：同一批次的结构必须具有相同的层数

    参数:
        structure_configs: 结构配置列表，每个元素包含:
            {
                'materials': ['Ge', 'SiO2', ...],   # 从上到下的材料
                'thicknesses': [0.6, 0.1, ...],    # 厚度，单位微米
                'database_path': '../database/'     # 材料数据库路径
            }
        wavelength_range: 波长范围 (min, max)，单位微米
        num_points: 计算的波长点数
        incident_angle: 入射角，弧度 (0 表示垂直入射)
        polarization: 0=TE, 1=TM
    """
    if len(structure_configs) == 0:
        print("错误: 没有提供结构配置")
        return None, None, None

    first_num_layers = len(structure_configs[0]["materials"])
    for i, config in enumerate(structure_configs):
        if len(config["materials"]) != first_num_layers:
            print(f"错误: 结构 {i} 的层数({len(config['materials'])}) 与第一个结构({first_num_layers}) 不匹配")
            return None, None, None

    # 波长与波矢（缓存）
    wavelengths, k = _get_wavelength_grid(wavelength_range, num_points)

    # 收集材料并缓存折射率
    database_path = structure_configs[0].get("database_path", "./database/")
    all_materials = set()
    for config in structure_configs:
        all_materials.update(config["materials"])

    refractive_indices_dict = {}
    for material in all_materials:
        ri = _get_material_refractive_index(material, database_path, wavelengths)
        if ri is None:
            print(f"错误: 没有 {material} 的数据")
            return None, None, None
        refractive_indices_dict[material] = ri

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device) if not isinstance(device, torch.device) else device
    batch_size = len(structure_configs)
    num_layers = first_num_layers
    wl_len = len(wavelengths)

    k_tensor = torch.tensor(k, dtype=torch.float32, device=device)

    thicknesses_batch = torch.zeros((batch_size, wl_len, num_layers + 2), dtype=torch.complex128, device=device)
    refractive_indices_batch = torch.zeros((batch_size, num_layers + 2, wl_len), dtype=torch.complex128, device=device)

    air_n = torch.ones((wl_len,), dtype=torch.complex128, device=device)
    zero_th = torch.zeros((wl_len,), dtype=torch.complex128, device=device)

    for batch_idx, config in enumerate(structure_configs):
        materials = config["materials"]
        thicknesses = np.asarray(config["thicknesses"], dtype=np.float32)

        th = torch.from_numpy(thicknesses).to(device=device, dtype=torch.float32).to(torch.complex128)
        th_full = torch.cat([zero_th[:1], th, zero_th[:1]])
        thicknesses_batch[batch_idx] = th_full.expand(wl_len, -1)

        n_list = [air_n]
        for m in materials:
            n_tensor = torch.from_numpy(refractive_indices_dict[m]).to(device=device, dtype=torch.complex128)
            n_list.append(n_tensor)
        n_list.append(air_n)
        refractive_indices_batch[batch_idx] = torch.stack(n_list, dim=0)

    with torch.no_grad():
        reflections, transmissions = TMM_solver(thicknesses_batch, refractive_indices_batch, k_tensor, incident_angle, polarization)

    reflections_np = reflections.cpu().numpy()
    transmissions_np = transmissions.cpu().numpy()

    return wavelengths, reflections_np, transmissions_np


def calculate_absorption(wavelengths, reflection, transmission):
    """
    从反射率和透射率计算吸收率
    A = 1 - R - T
    """
    absorption = 1 - reflection - transmission
    return absorption
