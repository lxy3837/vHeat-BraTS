#!/bin/bash
# vHeat BraTS 2021 Training Script
set -e

PRJ="/mnt/e/BIBM2026/HW-ProtoSeg_proposal/vHeat-main"
SEG="$PRJ/segmentation"
PRETRAINED="$PRJ/pretrained/vHeat_tiny.pth"

cd "$SEG"

# 确保权重链接可用
if [ ! -f pretrained/vHeat_tiny.pth ]; then
    mkdir -p pretrained
    ln -sf "$PRETRAINED" pretrained/vHeat_tiny.pth
fi

# 清理上次训练
rm -rf work_dirs/vheat_brats_tiny

echo "============================================"
echo " Starting vHeat BraTS 2021 Training"
echo " Config: upernet_vheat_brats_224_tiny.py"
echo " GPU: Single RTX 4060 8GB"
echo " Classes: 4 (BG/Edema/Enhancing/Necrotic)"
echo " Images: 69,726 train / 11,844 val"
echo "============================================"

PYTHONPATH="$SEG:$PYTHONPATH" $HOME/miniconda3/envs/vheat/bin/python tools/train.py \
    configs/vheat/upernet_vheat_brats_224_tiny.py \
    --work-dir work_dirs/vheat_brats_tiny \
    --launcher none
