#!/bin/bash
export PATH=/home/user/miniconda3/bin:$PATH
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate vheat

REMOTE_DIR="/home/user/vHeat-BraTS"

echo "[1/3] Cloning vHeat repo..."
rm -rf $REMOTE_DIR
git clone https://github.com/silverbullettt/vHeat.git $REMOTE_DIR

echo "[2/3] Downloading BraTS data..."
mkdir -p $REMOTE_DIR/segmentation/data/brats
cd $REMOTE_DIR/segmentation/data/brats
kaggle datasets download -d dschettler8845/brats-2021-task1
unzip brats-2021-task1.zip
rm brats-2021-task1.zip

echo "[3/3] Installing mmcv/mmseg..."
pip install openmim
mim install mmengine mmcv==2.0.0 mmsegmentation==1.1.0

echo "Step 2 done!"
