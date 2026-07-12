import nibabel as nib
import numpy as np
import os, sys, glob
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split

DATA = "/mnt/e/BIBM2026/HW-ProtoSeg_proposal/vHeat-main/segmentation/data/brats"
OUT = "/mnt/e/BIBM2026/HW-ProtoSeg_proposal/vHeat-main/segmentation/data/brats_2d"

os.makedirs(f"{OUT}/img/train", exist_ok=True)
os.makedirs(f"{OUT}/seg/train", exist_ok=True)
os.makedirs(f"{OUT}/img/val", exist_ok=True)
os.makedirs(f"{OUT}/seg/val", exist_ok=True)

# Map BraTS labels: 0=bg, 1=edema, 2=tumor, 3=enhancing (was 4 in BraTS)
def remap_seg(seg):
    seg = seg.astype(np.uint8)
    seg[seg == 4] = 3  # enhancing → class 3
    return seg

def normalize(img):
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return img

# Find all seg files
seg_files = []
for d in sorted(os.listdir(DATA)):
    dp = os.path.join(DATA, d)
    if not os.path.isdir(dp):
        continue
    for f in os.listdir(dp):
        if f.endswith("_seg.nii.gz"):
            seg_files.append(os.path.join(dp, f))
            break

# Also check root level
for f in glob.glob(f"{DATA}/*_seg.nii.gz"):
    seg_files.append(f)

seg_files = sorted(set(seg_files))
print(f"Found {len(seg_files)} cases")

# Train/val split
train_ids, val_ids = train_test_split(seg_files, test_size=0.15, random_state=42)
print(f"Train: {len(train_ids)}, Val: {len(val_ids)}")

def process_case(seg_path, split):
    case_dir = os.path.dirname(seg_path)
    case_name = os.path.basename(seg_path).replace("_seg.nii.gz", "")
    
    # Find modalities
    def find_mod(suffix):
        p = os.path.join(case_dir, f"{case_name}_{suffix}.nii.gz")
        if os.path.exists(p):
            return p
        return None
    
    t1ce = find_mod("t1ce")
    t2 = find_mod("t2")
    flair = find_mod("flair")
    
    if not all([t1ce, t2, flair]):
        return 0
    
    seg = nib.load(seg_path).get_fdata()
    t1ce_img = nib.load(t1ce).get_fdata()
    t2_img = nib.load(t2).get_fdata()
    flair_img = nib.load(flair).get_fdata()
    
    # Normalize each modality
    t1ce_img = normalize(t1ce_img)
    t2_img = normalize(t2_img)
    flair_img = normalize(flair_img)
    
    count = 0
    for z in range(seg.shape[2]):
        s = seg[:, :, z]
        if s.sum() == 0:
            continue  # skip slices with no tumor
        
        s = remap_seg(s)
        
        r = t1ce_img[:, :, z]
        g = t2_img[:, :, z]
        b = flair_img[:, :, z]
        
        # Stack as RGB: T1ce→R, T2→G, FLAIR→B
        rgb = np.stack([r, g, b], axis=-1)
        rgb = (rgb * 255).astype(np.uint8)
        
        # Save
        img_path = f"{OUT}/img/{split}/{case_name}_z{z:03d}.png"
        seg_path_out = f"{OUT}/seg/{split}/{case_name}_z{z:03d}.png"
        
        Image.fromarray(rgb).save(img_path)
        Image.fromarray(s).save(seg_path_out)
        count += 1
    
    return count

total = 0
for sp in tqdm(train_ids, desc="Train"):
    total += process_case(sp, "train")

val_total = 0
for sp in tqdm(val_ids, desc="Val"):
    val_total += process_case(sp, "val")

print(f"\nDone! Train slices: {total}, Val slices: {val_total}")
print(f"Total: {total + val_total}")
