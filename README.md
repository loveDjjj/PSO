# PSO Multilayer Optical Optimization

本项目用于多层薄膜结构的光学吸收谱计算与粒子群优化（Particle Swarm Optimization, PSO）。代码基于传输矩阵法（Transfer Matrix Method, TMM）计算多层结构的反射率、透射率和吸收率，并通过 PSO 搜索满足目标吸收谱的材料组合与层厚。

## 主要功能

- 多层薄膜结构的 TMM 光学计算
  - 计算反射率 `R`、透射率 `T` 和吸收率 `A = 1 - R - T`
  - 支持指定波长范围、采样点数、入射角和偏振模式
  - 支持批量结构计算，并优先使用 CUDA GPU 加速

- 基于 PSO 的结构优化
  - `PSO.py`：同时优化每层材料和连续厚度
  - `PSO_lisan.py`：同时优化每层材料和离散厚度
  - `PSO_lorentz.py`：固定两种材料交替排列，优化离散厚度，使吸收谱匹配洛伦兹峰目标

- 固定结构吸收谱计算
  - `calculate_structure_absorption.py` 可根据 YAML 配置计算指定结构的 `R/T/A` 光谱
  - 输出 CSV 数据和光谱图

- 材料数据库
  - 材料折射率数据存放在 `TMM/database/`
  - 当前包含 `Ag`、`Al`、`Al2O3`、`Au`、`Bi`、`Ge`、`HfO2`、`MgF2`、`Si`、`SiO2`、`TiO2`、`ZnS` 等材料的 Excel 数据

## 项目结构

```text
.
├── PSO.py                                # 连续厚度 + 材料选择 PSO 优化
├── PSO_lisan.py                          # 离散厚度 + 材料选择 PSO 优化
├── PSO_lorentz.py                        # 洛伦兹峰目标的交替材料厚度优化
├── lorentz_target.py                     # 洛伦兹目标谱生成
├── calculate_structure_absorption.py     # 固定结构 R/T/A 光谱计算
├── PSO_config.yaml                       # PSO.py 配置文件
├── PSO_lisan_config.yaml                 # PSO_lisan.py 配置文件
├── PSO_lorentz_config.yaml               # PSO_lorentz.py 配置文件
├── calculate_structure_absorption_config.yaml
└── TMM/
    ├── TMM.py                            # 传输矩阵法核心求解器
    ├── optical_calculator.py             # 光学计算封装与材料数据读取
    └── database/                         # 材料折射率数据库
```

## 环境依赖

建议使用 Python 3.10 或更高版本。

```bash
pip install numpy scipy pandas openpyxl pyyaml torch tqdm matplotlib
```

说明：

- `torch` 用于 GPU/CPU 张量计算。如果安装了 CUDA 版本的 PyTorch，程序会自动优先使用 GPU。
- `pandas` 和 `openpyxl` 用于读取 `TMM/database/` 中的 Excel 材料数据库。
- 大规模 PSO 配置对显存和内存要求较高，首次运行建议先把配置中的 `population_start`、`population_end`、`num_iterations` 和 `batch_size` 调小。

## 快速开始

### 1. 计算固定结构吸收谱

先编辑 `calculate_structure_absorption_config.yaml`：

```yaml
structure:
  materials:
    - Ge
    - SiO2
    - Al
  thickness_um:
    - 0.49
    - 0.68
    - 0.1

optical:
  wavelength_range: [3.0, 6.0]
  num_wavelengths: 1000
  database_path: ./TMM/database
  incident_angle_deg: 0.0
  polarization: 0

output:
  csv_path: ./outputs_structure_absorption/absorption_spectrum.csv
  plot_path: ./outputs_structure_absorption/rta_spectrum.png
```

运行：

```bash
python calculate_structure_absorption.py
```

也可以指定其他配置文件：

```bash
python calculate_structure_absorption.py -c your_config.yaml
```

输出：

- `absorption_spectrum.csv`：包含 `wavelength_um`、`reflection`、`transmission`、`absorption`
- `rta_spectrum.png`：反射率、透射率、吸收率曲线图

### 2. 运行连续厚度 PSO 优化

编辑 `PSO_config.yaml` 后运行：

```bash
python PSO.py
```

该模式会搜索：

- 每层材料：从 `materials` 列表中选择
- 每层厚度：在 `thickness_continuous.min_um` 到 `thickness_continuous.max_um` 之间连续取值
- 目标吸收谱：由 `target_bands` 定义

示例目标：

```yaml
target_bands:
  - [3.0, 5.0, 1.0]
  - [5.0, 8.0, 0.0]
  - [8.0, 13.0, 1.0]
```

表示希望结构在 `3-5 um` 和 `8-13 um` 高吸收，在 `5-8 um` 低吸收。

### 3. 运行离散厚度 PSO 优化

编辑 `PSO_lisan_config.yaml` 后运行：

```bash
python PSO_lisan.py
```

相比 `PSO.py`，该模式会把厚度约束到离散网格：

```yaml
thickness_discrete:
  min_um: 0.01
  max_um: 0.30
  step_um: 0.01
```

适用于需要制造约束、固定厚度步进或减少搜索空间的场景。

### 4. 运行洛伦兹峰目标优化

编辑 `PSO_lorentz_config.yaml` 后运行：

```bash
python PSO_lorentz.py
```

该模式要求 `materials` 中包含两个材料，并按顺序构造交替层，例如：

```yaml
materials:
  - Ge
  - SiO2

num_layers: 8
```

会生成：

```text
Ge / SiO2 / Ge / SiO2 / ...
```

目标吸收谱由 `lorentz_target` 定义：

```yaml
lorentz_target:
  combine: max
  clip: true
  peaks:
    - center_um: 3.6
      fwhm_um: 0.04
      amplitude: 1.0
    - center_um: 5.8
      fwhm_um: 0.04
      amplitude: 1.0
```

如果需要在峰值附近加密采样，可使用：

```yaml
wavelength_sampling:
  mode: multi_center_dense
  centers_um: [3.6, 5.8]
  half_width_um: 0.2
  points_peak: 400
  points_background: 200
```

## 配置文件说明

### 材料与层数

```yaml
materials:
  - Al2O3
  - Bi
  - Ge
  - MgF2

num_layers: 8
```

- `materials`：参与优化的候选材料，名称必须与 `TMM/database/` 中的 Excel 文件名一致
- `num_layers`：待优化的薄膜层数，不包括可选固定底层

### 固定底层

```yaml
base_layer:
  material: Au
  thickness_um: 0.1
```

如果配置了 `base_layer`，程序会把它追加到优化层底部。

### PSO 参数

```yaml
population_start: 100000
population_end: 100000
num_iterations: 50
batch_size: 8196
w: 0.7
c1: 1.5
c2: 1.5
random_seed: 40
```

- `population_start` / `population_end`：粒子数量，可设置为相同值，也可线性递减
- `num_iterations`：迭代次数
- `batch_size`：每次送入 TMM 计算的粒子批大小
- `w`：惯性权重
- `c1`：个体学习因子
- `c2`：群体学习因子
- `random_seed`：随机种子

### 光学计算参数

```yaml
wavelength_range: [3.0, 13.0]
num_wavelengths: 200
focus_range: [3.0, 13.0]
database_path: ./TMM/database
incident_angle_deg: 0.0
polarization: 0
```

- `wavelength_range`：计算波长范围，单位为微米
- `num_wavelengths`：波长采样点数
- `focus_range`：计算 loss 时关注的波段
- `incident_angle_deg`：入射角，单位为度
- `polarization`：偏振模式，`0` 表示 TE，`1` 表示 TM

### 可视化输出

```yaml
visualization:
  enabled: true
  output_dir: ./outputs_pso
```

启用后会输出最优吸收谱图和重复结构统计图。不同脚本的默认输出目录如下：

- `PSO.py` / `PSO_lisan.py`：`outputs_pso/`
- `PSO_lorentz.py`：`outputs_pso_lorentz/`
- `calculate_structure_absorption.py`：`outputs_structure_absorption/`

## 输出结果

PSO 优化结束后，终端会打印：

- 最优材料序列 `Materials (top -> bottom)`
- 最优厚度 `Thickness (um)`
- 最优得分 `Best Score`
- 总评估次数、唯一结构数量和重复比例

可视化开启时会生成：

- `pso_best_spectrum.png` 或 `pso_lorentz_best_spectrum.png`
- `pso_repeats_top.png`
- `pso_repeats_pie.png`
- `pso_repeat_loss_curve.png`
- `pso_lorentz_best_per_iter.txt`，仅 `PSO_lorentz.py`

## 注意事项

- 材料名称必须和 `TMM/database/*.xlsx` 文件名一致，例如材料 `Ge` 对应 `Ge.xlsx`。
- 厚度单位统一为微米 `um`。
- 当前配置文件中的默认粒子数较大，普通电脑直接运行可能非常慢或显存不足。调试时建议先使用较小配置，例如：

```yaml
population_start: 1000
population_end: 1000
num_iterations: 5
batch_size: 256
```

- 如果没有可用 CUDA GPU，程序会自动使用 CPU，但大规模搜索会明显变慢。
- 运行结果目录和 `__pycache__/` 通常不建议提交到 GitHub，可在 `.gitignore` 中排除。

## 典型工作流

1. 准备或确认 `TMM/database/` 中存在所需材料的折射率数据。
2. 根据目标选择优化脚本：
   - 普通分段目标谱：使用 `PSO.py` 或 `PSO_lisan.py`
   - 窄带洛伦兹峰目标：使用 `PSO_lorentz.py`
   - 已知结构验证：使用 `calculate_structure_absorption.py`
3. 修改对应 YAML 配置文件。
4. 先用小粒子数测试程序是否正常运行。
5. 增大 `population_start`、`num_iterations` 和 `num_wavelengths` 进行正式优化。
6. 查看输出图像、CSV 或终端打印的最优结构。
