# vHeat BraTS 2021 训练环境搭建与实验记录

> **论文方向**: HW-ProtoSeg (Heat-Wave-Prototype Segmentation)
> **目标期刊**: BIBM 2026（老师有绿色通道）
> **实验日期**: 2026-07-11
> **机器**: RTX 4060 8GB, Windows 11 + WSL 2 (Ubuntu 22.04)

---

## 1. 环境搭建

### 1.1 WSL 环境
- Windows 11 宿主机，WSL 2 运行 Ubuntu 22.04
- 使用镜像网络模式（`wsl.conf` 中 `[wsl2] networkingMode=mirrored`），Windows VPN 可直通 WSL
- 数据存储在 Windows 端 `E:\BIBM2026\HW-ProtoSeg_proposal\vHeat-main\`，WSL 通过 `/mnt/e/` 访问

### 1.2 软件栈
| 组件 | 版本 | 说明 |
|------|------|------|
| CUDA Toolkit | 12.1 | 与 RTX 4060 驱动兼容 |
| Python | 3.10 | conda 环境 `vheat` |
| PyTorch | 2.1.2+cu121 | pip 安装 |
| mmengine | 0.10.x | OpenMMLab 训练框架 |
| mmcv | 2.x | OpenMMLab CV 基础库 |
| mmsegmentation | 1.x | OpenMMLab 语义分割 |
| NumPy | 1.26.4 | **注意**: 必须 < 2.0，否则与 PyTorch 2.1.2 冲突 |
| timm | 0.9.x | Transformer 图像模型库 |
| nibabel | 5.x | 医学影像 NIfTI 读写 |
| Pillow | 10.x | 2D 图像读写 |

Conda 环境路径: `/home/lenovo/miniconda3/envs/vheat/`

### 1.3 预训练权重
- 文件: `pretrained/vHeat_tiny.pth`
- 模型: vHeat-Tiny (dims=96, depths=(2,2,6,2))
- 来源: 官方发布（ImageNet 预训练）
- 大小: ~170MB

---

## 2. ADE20K 验证训练（已完成）

### 目的
验证 vHeat 环境能正常训练，确认 CUDA/GPU 正常工作。

### 配置
- 配置文件: `segmentation/configs/vheat/upernet_vheat_160k_ade20k_512x512_tiny.py`
- 修改: `batch_size=2`, `pretrained` 指向正确路径, 添加 `ann_file` 支持
- 数据集: ADE20K（150 类，20,210 张训练图）

### 结果
- 训练正常启动，CUDA 正常工作
- 验证完成后中断，转入 BraTS 实验

---

## 3. BraTS 2021 数据集

### 3.1 下载
- 平台: Kaggle（`dschettler8845/brats-2021-task1`）
- 工具: `kaggle` CLI（版本 1.6.17），需 `~/.kaggle/kaggle.json` 认证
- 大小: ~13GB（压缩包）
- 注意: `kagglehub` 包有版本冲突，改用 kaggle CLI

### 3.2 解压
- 原始 `.zip` 内含 `.tar` 文件，需两次解压
- 部分病例在 `BraTS2021_XXXXX/` 子目录中
- 最终得到 1251 个病例的 NIfTI 文件（`.nii.gz`）

### 3.3 3D NIfTI → 2D RGB 切片转换

**核心脚本**: `convert_brats.py`

**转换逻辑**:
| 通道 | MRI 模态 | 物理含义 | 对应分支 |
|------|---------|---------|---------|
| R (红) | T1ce | 增强肿瘤高对比度 | Wave branch |
| G (绿) | T2 | 水肿区域扩散 | Heat branch |
| B (蓝) | FLAIR | 脑脊液抑制 | Prototype branch |

**预处理**:
- 每个模态独立归一化: `clamp(1%, 99%)` → `min-max normalize` → `×255`
- 跳过无肿瘤切片（`seg.sum() == 0`）
- 标签映射: 原始 0/1/2/4 → 统一 0/1/2/3（坏死核心标签 4→3）

**输出**:
- 格式: PNG（lossless）
- 尺寸: 240×240（原始轴向分辨率）
- 训练阶段会被 Resize 到 224×224

**数据统计**:
| 集合 | 切片数 | 图像路径 |
|------|--------|---------|
| Train | 69,663 | `segmentation/data/brats_2d/img/train/` |
| Val | 11,844 | `segmentation/data/brats_2d/img/val/` |
| **合计** | **81,507** | 标注路径 `seg/train/` 和 `seg/val/` |

**索引文件**:
- `segmentation/data/brats_2d/train.txt` — 69,663 行（纯文件名，无后缀）
- `segmentation/data/brats_2d/val.txt` — 11,844 行（纯文件名，无后缀）

---

## 4. BraTS 训练配置

### 4.1 配置文件

**文件**: `segmentation/configs/vheat/upernet_vheat_brats_224_tiny.py`

**关键配置项**:

```python
# 基础配置
_base_ = [
    '../_base_/datasets/brats_rgb.py',
    '../_base_/default_runtime.py',
    # 注意: schedule_160k.py 已移除，避免 SGD optimizer 与 AdamW 冲突
]

# 输入
crop_size = (224, 224)        # 224×224 三通道 RGB
num_classes = 4               # 0=背景, 1=水肿, 2=增强肿瘤, 3=坏死核心

# 骨干网络
backbone: MMSEG_VHEAT
  dims = 96
  depths = (2, 2, 6, 2)      # Tiny 版
  drop_path_rate = 0.2

# 解码头
decode_head: UPerHead (512 channels)
auxiliary_head: FCNHead (256 channels)

# 优化器
optim_wrapper: AdamW
  lr = 6e-5
  betas = (0.9, 0.999)
  weight_decay = 0.01

# 学习率调度
param_scheduler:
  LinearLR (warmup 1500 iters) → PolyLR (power=1.0, 160k iters)

# 训练
IterBasedTrainLoop: max_iters=160000, val_interval=4000
batch_size = 8
num_workers = 4
dataset: BaseSegDataset + ann_file 模式
  data_root = /mnt/e/.../brats_2d
  img_suffix = '.png'         # 关键: 指定 PNG 后缀
  seg_map_suffix = '.png'

# 评估
val_evaluator: IoUMetric ['mIoU', 'mDice']
```

### 4.2 训练启动

```bash
cd segmentation
PYTHONPATH="$SEG:$PYTHONPATH" $HOME/miniconda3/envs/vheat/bin/python tools/train.py \
    configs/vheat/upernet_vheat_brats_224_tiny.py \
    --work-dir work_dirs/vheat_brats_tiny \
    --launcher none
```

入口脚本: `train_brats.sh`

---

## 5. 遇到的问题与解决

| # | 问题 | 原因 | 解决方案 |
|---|------|------|---------|
| 1 | PyTorch 下载慢 | 海外源限速 | 切换到清华镜像源 |
| 2 | WSL VPN 不通 | 镜像网络模式下 VPN 问题 | 配置 `wsl.conf` 使用宿主机网络 |
| 3 | ADE20K 标注缺失 | 部分图片无标注 | 生成 `training.txt` 索引文件，配置 `ann_file` |
| 4 | ADE20K 路径重复 | 索引文件用了相对路径 | 改为纯文件名 |
| 5 | SyncBN + batch=1 崩溃 | BN 在 1×1 空间上除法异常 | batch_size 改为 2 |
| 6 | `split` 参数报错 | BaseSegDataset 不支持 split | 改用 `ann_file` 指定 |
| 7 | kaggle CLI 找不到 | PATH 未包含 `~/.local/bin` | 使用完整路径 |
| 8 | PIL 未安装 | convert_brats.py 依赖 Pillow | `pip install Pillow` |
| 9 | data_preprocessor 缺 type | 配置不完整 | 添加 `type='SegDataPreProcessor'` |
| 10 | **NumPy 2.2.6 导致 PyTorch 崩溃** | NumPy 2.x API 不兼容 PyTorch 2.1.2 | **降级到 `numpy<2` (1.26.4)** |
| 11 | **AdamW 收到非法 momentum 参数** | `schedule_160k.py` base config 的 SGD `momentum=0.9` 被合并进 AdamW | 移除 `_base_` 中的 `schedule_160k.py` 引用 |
| 12 | **图片 .png 后缀无法识别** | mmseg 默认追加 `.jpg`, train.txt 无后缀 | 配置中添加 `img_suffix='.png'` + `seg_map_suffix='.png'` |
| 13 | PowerShell→WSL `$HOME` 展开错误 | PowerShell 先展开 `$HOME` 为 `C:\Users\lenovo` | 使用完整路径 `/home/lenovo/...` |

---

## 6. 当前训练状态

**启动时间**: 2026-07-11 18:41

**初始指标** (Iter 50):

| 指标 | 值 |
|------|-----|
| loss | 1.9551 |
| decode.loss_ce | 1.3600 |
| aux.loss_ce | 0.5950 |
| decode.acc_seg | 45.19% |
| GPU 显存 | 6,556 MB / 8,192 MB |
| 每 iter 时间 | ~0.31s |
| 预计总时长 | ~3 小时 |
| 预计完成 | 21:39 |

**Checkpoint 策略**: 每 4000 iter 保存一次，同时进行 validation（mIoU + mDice）

**输出目录**: `segmentation/work_dirs/vheat_brats_tiny/`

---

## 7. 后续计划

1. **训练完成** → 评估 BraTS 上的 mIoU 和 mDice
2. **分析结果** → 检查各类别分割效果（水肿 vs 增强肿瘤 vs 坏死核心）
3. **HW-ProtoSeg 实验设计** → 基于 vHeat baseline，设计三管齐下（Heat + Wave + Prototype）的改进方案
4. **论文撰写** → BIBM 2026 投稿

---

## 附录: 关键文件索引

| 文件 | 用途 |
|------|------|
| `segmentation/configs/vheat/upernet_vheat_brats_224_tiny.py` | BraTS 训练配置 |
| `convert_brats.py` | 3D NIfTI → 2D RGB 切片转换 |
| `train_brats.sh` | BraTS 训练入口脚本 |
| `segmentation/data/brats_2d/train.txt` | 训练集索引 (69,663 行) |
| `segmentation/data/brats_2d/val.txt` | 验证集索引 (11,844 行) |
| `pretrained/vHeat_tiny.pth` | 预训练权重 (ImageNet) |
| `setup_wsl.sh` | WSL 环境一键安装脚本 |
