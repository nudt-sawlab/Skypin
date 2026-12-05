# skypin

基于深度学习特征匹配（RoMa / ELoFTR）实现无人机（DJI）查询图像与卫星参考地图的匹配，完成目标点的三维定位。

## 快速开始

在项目根目录执行以下命令，使用 Linux 环境文件安装依赖。

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 conda env create -f roma.yml
conda activate crop2loc
mkdir -p pretrained/roma pretrained/eloftr
```

### 下载权重

权重单独下载。按使用的匹配器创建目录，并将上游文件保存到表中的路径。默认配置使用 RoMa，需要前两项；ELoFTR 只需第三项。

| 用途 | 本地路径 | 下载 |
|------|----------|------|
| RoMa 匹配器 | `pretrained/roma/minima_roma.pth` | [MINIMA RoMa](https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth) |
| RoMa 特征提取器 | `pretrained/roma/dinov2_vitl14_pretrain.pth` | [DINOv2 ViT-L/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) |
| ELoFTR 匹配器 | `pretrained/eloftr/minima_eloftr.ckpt` | [MINIMA ELoFTR](https://github.com/LSXI7/storage/releases/download/MINIMA/minima_eloftr.ckpt) |


### 运行 scene1 样例

默认配置使用 RoMa 处理 scene1 的 3 张热红外图像。切换匹配器时，在 `target_config/config_duibi_crop.yml` 中将 `selected_methods` 设为 `["eloftr"]`，或用 `["roma", "eloftr"]` 依次运行两种方法。

```bash
python run_base.py
```

核对终端列出的场景和匹配器，输入 `y` 开始。默认运行会向以下文件追加记录，每行对应一个标注点。

- `output/result_homography/2crop/sat/scene1/thermal/roma_thermal.json`
- `output/result_raytrace/2crop/sat/scene1/thermal/roma_thermal.json`

已在 Linux CPU 环境中用 scene1 的一张热红外图像验证 RoMa 和 ELoFTR，两个匹配器均生成了单应性与射线定位结果。

## 目录

- [项目简介](#项目简介)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [数据集结构](#数据集结构)
- [数据格式说明](#数据格式说明)
- [配置文件说明](#配置文件说明)
- [参数设置](#参数设置)
- [输出结果说明](#输出结果说明)
- [处理流程](#处理流程)
- [常见问题](#常见问题)
- [许可证](#许可证)
- [第三方组件与许可](#第三方组件与许可)

---

## 项目简介

本项目用于将无人机拍摄的查询图像（RGB 或热红外）与卫星参考地图（DOM/DSM）进行特征匹配，通过单应性变换（Homography）或光线追踪（Ray Tracing）方法，计算出目标点在地理坐标系下的三维位置。

支持的匹配算法

| 算法 | 入口脚本 | 类型 | 说明 |
|------|---------|------|------|
| **RoMa** | `run_base.py` | 稠密匹配 | 基于 DINOv2 特征的稠密对应估计 |
| **ELoFTR** | `run_base.py` | 半稠密匹配 | Efficient LoFTR，无需关键点检测器 |

---

## 项目结构

```
skypin/
├── run_base.py                          # 主入口：RoMa / ELoFTR 匹配定位
├── roma.yml                             # Conda 环境导出（RoMa / ELoFTR）
│
├── configs/                             # 匹配算法配置
│   ├── roma.yml                         # RoMa 匹配参数
│   └── eloftr.yml                       # ELoFTR 匹配参数
│
├── target_config/                       # 实验配置
│   └── config_duibi_crop.yml            # run_base.py 使用的主配置
│
├── pretrained/                          # 本地创建，存放下载的权重
│   ├── roma/
│   │   ├── minima_roma.pth              # RoMa 模型权重
│   │   └── dinov2_vitl14_pretrain.pth   # DINOv2 特征提取器权重
│   └── eloftr/
│       └── minima_eloftr.ckpt           # ELoFTR 模型权重
│
├── data/                                # 数据目录
│   ├── dji_dataset/                     # 无人机查询数据集
│   │   └── data/
│   │       ├── GT.json                  # 所有目标点的真值坐标
│   │       └── scene1/
│   │           ├── rgb/                 # RGB 相机数据
│   │           └── thermal/             # 热红外相机数据
│   └── reference/                       # 参考地图，文件路径见实验配置的 map 字段
│
├── utils/                               # 工具模块
│   ├── config_manager.py                # YAML 配置管理
│   ├── utils.py                         # 通用工具函数
│   └── generate_dji.py                  # 无人机姿态采样/seed 生成
│
├── immatch/                             # 图像匹配与定位框架
│   ├── modules/                         # 匹配算法封装
│   │   ├── base.py                      # 抽象基类
│   │   ├── roma.py                      # RoMa 匹配器
│   │   └── eloftr.py                    # ELoFTR 匹配器
│   ├── utils/                           # 工具函数
│   │   ├── transform.py                 # 坐标变换（四元数、旋转矩阵、CGCS2000↔WGS84）
│   │   ├── visualize.py                 # 匹配结果可视化
│   │   ├── proj2map_video_duibi_crop.py # 参考地图裁剪生成
│   │   ├── geometry.py                  # 几何计算
│   │   └── mountain_detection.py        # 地形分类（山地/平地）
│   └── localize/                        # 定位模块
│       ├── dom_localize.py              # 基于 DOM 的定位
│       ├── hlocalize_domdsm_exp.py      # 基于单应性变换的定位
│       ├── ray_localization_exp.py      # 基于光线追踪的定位
│       └── target_localize.py           # 目标点提取
│
├── third_party/                         # 第三方匹配算法源码
│   ├── RoMa/                            # RoMa v1
│   └── eloftr/                          # ELoFTR
│
└── output/                              # 输出结果目录
    ├── result_homography/               # 单应性定位结果
    └── result_raytrace/                 # 光线追踪定位结果
```

---

## 数据集结构

```
data/
├── dji_dataset/
│   └── data/
│       ├── GT.json                          # 全局目标真值（CGCS2000 坐标）
│       └── scene1/                          # 场景文件夹（随附 scene1）
│           ├── rgb/                         # RGB 相机
│           │   ├── img/                     # 查询图像 (.jpg)
│           │   │   ├── 20250814_103439752.jpg
│           │   │   ├── 20250814_103450043.jpg
│           │   │   └── ...
│           │   ├── pixel.json               # 目标在查询图像中的像素坐标
│           │   └── subs_all.txt             # 相机内外参（焦距、WGS84 坐标、姿态角）
│           └── thermal/                     # 热红外相机（结构同 rgb）
│               ├── img/
│               ├── pixel.json
│               └── subs_all.txt
│
└── reference/
    └── Satellite/                           # DOM 与 DSM 的文件路径见实验配置
```

---

## 数据格式说明

### 1. GT.json（目标真值坐标）

坐标系为 **CGCS2000 投影坐标**（单位：米）。下例数值仅用于说明字段格式。

```json
{
    "points": [
        {"idx": 0, "x": 400000.0, "y": 3100000.0, "z": 20.0},
        {"idx": 1, "x": 400010.0, "y": 3100020.0, "z": 21.0},
        {"idx": "a", "x": 400020.0, "y": 3100040.0, "z": 22.0}
    ]
}
```

| 字段 | 说明 |
|------|------|
| `idx` | 目标点编号（数字或字母），与 `pixel.json` 中的 `id` 对应 |
| `x` | 东坐标（Easting，米） |
| `y` | 北坐标（Northing，米） |
| `z` | 高程（米） |

### 2. pixel.json（目标在查询图像中的像素坐标）

```json
[
  {
    "image": "20250814_103439752.jpg",
    "points": [
      {"id": "0", "pixel": [945.0, 541.0]},
      {"id": "1", "pixel": [800.0, 600.0]}
    ]
  }
]
```

| 字段 | 说明 |
|------|------|
| `image` | 查询图像文件名 |
| `id` | 目标点编号，对应 GT.json 中的 `idx` |
| `pixel` | 目标在该图像中的像素坐标 `[x, y]` |

### 3. subs_all.txt（相机内外参数据）

每行对应一张图像。以下拍摄参数为格式示例。

```
20250814_103439752.jpg: [iso: 120] [shutter: 1/1250.0] [fnum: 1.7] [ev: 0] [color_md: default] [ae_meter_md: 1] [focal_len: 24.00] [dzoom_ratio: 1.00], [latitude: 30.000000] [longitude: 114.000000] [rel_alt: 150.388 abs_alt: 167.555] [gb_yaw: 79.1 gb_pitch: -44.9 gb_roll: 0.0] [dehaze_level: 0] [dehaze_mode: 0]
```

关键字段说明：

| 字段 | 说明 |
|------|------|
| `focal_len` | 等效焦距（mm） |
| `latitude` / `longitude` | WGS84 经纬度 |
| `rel_alt` / `abs_alt` | 相对高度 / 绝对海拔高度（米） |
| `gb_yaw` | 云台偏航角（度） |
| `gb_pitch` | 云台俯仰角（度，负值表示向下） |
| `gb_roll` | 云台翻滚角（度） |

### 4. 参考地图（DOM / DSM）

| 文件 | 格式 | 说明 |
|------|------|------|
| `*_DOM.tif` | GeoTIFF | 数字正射影像图，RGB 卫星影像（带地理参考） |
| `*_DSM.tif` | GeoTIFF | 数字地表模型，每像素一个高程值 |

---

## 配置文件说明

### 实验主配置（`target_config/`）

- **`config_duibi_crop.yml`** — `run_base.py` 使用（RoMa / ELoFTR）

主要配置项：

```yaml
# 选择要测试的数据模态
selected_modalities: ["thermal"]        # 可选: "rgb", "thermal"

# 选择匹配方法
selected_methods: ["roma"]          # run_base.py 可选: "roma", "eloftr"

# 选择场景
selected_scenes: ["scene1"]         # 随附 scene1，其他场景需自行提供数据

# 选择参考地图类型
selected_map_types: ["sat"]         # 随附卫星地图；uav 需要另行准备地图

# 查询图像设置
query:
  single_query_enable: false        # true: 只测试指定图像; false: 测试全部
  # single_query_name: ["20250814_103439813"]  # 指定图像名（不含扩展名）

# 定位方法开关
result:
  homography_flag: true             # 启用单应性变换定位
  ray_trace_flag: true              # 启用光线追踪定位

# 调试模式
debug: false                        # true: 只生成可视化图片，不执行定位
test_all_ratios: true               # 按当前入口的外接框裁剪配置执行定位

```

### 匹配算法配置（`configs/`）

#### `configs/roma.yml`
```yaml
example:
  class: 'RoMa'
  weights_path: 'pretrained/roma/minima_roma.pth'
  dinov2_weights_path: 'pretrained/roma/dinov2_vitl14_pretrain.pth'
  use_coarse_only: False        # True: 仅粗匹配（省显存）
  coarse_res: 560               # 粗匹配分辨率（需为 14 的倍数）
```

#### `configs/eloftr.yml`
```yaml
example:
  class: "ELoFTR"
  ckpt: "pretrained/eloftr/minima_eloftr.ckpt"
  match_threshold: 0.2          # 匹配置信度阈值
  imsize: 640                   # 输入图像尺寸
```

---

## 参数设置

### 核心参数速查表

| 参数 | 文件 | 说明 |
|------|------|------|
| `selected_modalities` | `target_config/*.yml` | 测试数据类型：`["rgb"]`, `["thermal"]`, `["rgb","thermal"]` |
| `selected_methods` | `target_config/*.yml` | 匹配方法选择 |
| `selected_scenes` | `target_config/*.yml` | 场景选择 |
| `selected_map_types` | `target_config/*.yml` | 参考地图类型：`["sat"]` 或 `["uav"]` |
| `single_query_enable` | `target_config/*.yml` → `query` | `true` 时可指定特定图像进行测试 |
| `single_query_name` | `target_config/*.yml` → `query` | 指定图像名列表（不含 `.jpg` 后缀） |
| `homography_flag` | `target_config/*.yml` → `result` | 是否启用单应性变换定位 |
| `ray_trace_flag` | `target_config/*.yml` → `result` | 是否启用光线追踪定位 |
| `test_all_ratios` | `target_config/*.yml` | 是否按当前入口的外接框裁剪配置执行定位 |
| `debug` | `target_config/*.yml` | `true` 时只生成可视化图片 |
| `rot.rot_flag` | `target_config/*.yml` | 匹配前是否旋转参考图像 |

### Seed 参数（参考地图采样）

控制参考地图裁剪时的姿态采样范围：

```yaml
seed:
  seed_int_trans_x: 0     # X 方向平移间隔
  seed_num_trans_x: 1     # X 方向采样数量
  seed_int_trans_y: 0     # Y 方向平移间隔
  seed_num_trans_y: 1     # Y 方向采样数量
  seed_int_trans_z: 0     # Z 方向平移间隔
  seed_num_trans_z: 1     # Z 方向采样数量
  seed_int_yaw: 1         # 偏航角间隔
  seed_num_yaw: 1         # 偏航角采样数量
```

---

## 输出结果说明

### 输出目录结构

```
output/
├── result_homography/                      # 单应性定位结果
│   └── 2crop/{map_type}/{scene}/{modality}/
│       └── {method}_{modality}.json
└── result_raytrace/                        # 光线追踪定位结果
    └── 2crop/{map_type}/{scene}/{modality}/
        └── {method}_{modality}.json

data/{scene}_{modality}/{map_type}/{method}_2crop/
├── reference/                              # 裁剪后的参考图像
│   ├── rgb/                                # 参考图像 RGB
│   ├── npy/                                # 深度/坐标数据
│   └── world_point.npy                     # 参考 DSM 高程缓存
├── match/                                  # 匹配可视化图像
├── homography/                             # 单应性变换结果图像
├── ray_trace/                              # 光线追踪结果 (.npz)
└── rot/                                    # 旋转后的参考图像
```

### 结果记录

结果采用 JSON Lines 格式，沿用 `.json` 扩展名。每行对应一张查询图像中的一个标注点，重复运行会追加记录。

| 字段 | 含义 |
|------|------|
| `image_name` | 图像名及裁剪方式后缀 |
| `gt_id` | 对应 `GT.json` 的点编号 |
| `est_xyz`、`gt_xyz` | 估计和真值的三维坐标，单位为米 |
| `distance` | 两组三维坐标之间的欧氏距离，单位为米 |

---

## 处理流程

```
                    DJI 查询图像 (RGB / Thermal)
                              │
                              ▼
                ┌─────────────────────────────┐
                │  1. 加载配置和数据            │
                │  - 读取 YAML 配置文件         │
                │  - 加载查询图像及相机参数       │
                │  - 加载参考地图 DOM/DSM        │
                │  - 加载目标真值 GT.json        │
                └──────────────┬──────────────┘
                              │
                              ▼
                ┌─────────────────────────────┐
                │  2. 生成参考地图裁剪           │
                │  - 根据相机姿态采样多组位姿     │
                │  - 从 DOM 裁剪对应区域         │
                │  - 提取 DSM 深度和世界坐标      │
                └──────────────┬──────────────┘
                              │
                              ▼
                ┌─────────────────────────────┐
                │  3. 特征匹配                  │
                │  - 查询图像 vs 各参考裁剪       │
                │  - 使用 RoMa / ELoFTR            │
                │  - 选择最佳匹配（最多对应点）    │
                └──────────────┬──────────────┘
                              │
                              ▼
                ┌─────────────────────────────┐
                │  4. 三维定位                  │
                │  ┌───────────┬─────────────┐ │
                │  │ 单应性变换  │  光线追踪    │ │
                │  │ H矩阵映射  │  射线与DSM   │ │
                │  │ 像素→参考  │  交叉计算    │ │
                │  │ →世界坐标  │  →世界坐标   │ │
                │  └───────────┴─────────────┘ │
                └──────────────┬──────────────┘
                              │
                              ▼
                ┌─────────────────────────────┐
                │  5. 评估与保存                │
                │  - 与 GT 真值计算定位误差       │
                │  - 保存结果 JSON              │
                │  - 保存匹配可视化图像          │
                └─────────────────────────────┘
```

---

## 常见问题

### 1. CUDA out of memory（显存不足）

- 在 `configs/roma.yml` 中设置 `use_coarse_only: True`，仅使用粗匹配
- 在 `configs/eloftr.yml` 中降低 `imsize`（如 480）

### 2. GDAL/rasterio 安装失败

可使用 conda-forge 安装地理空间依赖：

```bash
conda install -c conda-forge gdal rasterio pyproj -y
```

### 3. 模型权重文件找不到

RoMa 读取 `configs/roma.yml` 中的 `weights_path` 和 `dinov2_weights_path`。ELoFTR 读取 `configs/eloftr.yml` 中的 `ckpt`。请从项目根目录运行，核对下载文件名与配置中的相对路径。[下载权重](#下载权重)

### 4. 数据集路径报错

确保数据目录结构严格按照 [数据集结构](#数据集结构) 组织。缺少文件（如 `pixel.json` 或 `subs_all.txt`）会导致运行失败。

### 5. 如何添加新场景

1. 在 `data/dji_dataset/data/` 下创建新场景文件夹（如 `scene2/`）
2. 按照 `scene1` 的结构放置 `rgb/` 和 `thermal/` 数据
3. 在 `GT.json` 中添加新场景的目标真值
4. 在 `target_config/*.yml` 中的 `map` 部分添加新场景的 DOM/DSM 路径
5. 将新场景名加入 `selected_scenes`

## 许可证

skypin 的原创代码采用 [MIT 许可证](LICENSE)。许可范围仅限代码。样例影像、标注、DOM/DSM 地图及其衍生数据的使用和再分发须遵循相应权利人的授权。第三方代码和预训练权重适用各自的许可条款。

## 第三方组件与许可

| 组件 | 在本项目中的用途 | 许可与来源 |
|------|----------------|------------|
| Image Matching Toolbox | `immatch/` 中复用的匹配接口与工具 | [MIT 许可及原作者声明](LICENSES/image-matching-toolbox-MIT.txt) |
| RoMa | 稠密图像匹配 | [RoMa MIT 许可证](third_party/RoMa/LICENSE) |
| DINOv2 | RoMa 的图像特征提取器 | [RoMa 上游许可说明](third_party/RoMa/README.md#license) · [DINOv2 Apache-2.0 许可证](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) |
| Efficient LoFTR | 半稠密图像匹配 | [Apache-2.0 许可证](third_party/eloftr/LICENSE) |
| MINIMA | 两种匹配器的预训练权重，由使用者从上游下载 | [MINIMA 项目](https://github.com/LSXI7/MINIMA) |
