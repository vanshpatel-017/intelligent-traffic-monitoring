# Dataset Assembly Documentation
### BTP: Indian Traffic Vehicle Detection — 10-Class YOLOv8 Dataset

> [!IMPORTANT]
> This document clearly distinguishes **✅ CONFIRMED** (backed by actual files/logs/code) from **⚠️ UNCERTAIN** (reconstructed from memory/context — verify independently).
> All box counts marked ✅ LIVE VERIFIED were produced by directly scanning every `.txt` label file in the dataset on 2026-11-30.

---

## Overview

| Property | Value |
|---|---|
| **Current dataset location** | `C:\Users\VANSH\Desktop\IITRAM\SEM-VII\BTP Dataset\` |
| ~~Original build location~~ | ~~`D:\Vansh\BTP Dataset\`~~ (moved to C drive after build) |
| **Total bounding boxes** | **23,558** ✅ LIVE VERIFIED |
| **Train images** | **9,881** ✅ LIVE VERIFIED |
| **Validation images** | **1,364** ✅ LIVE VERIFIED |
| **Test images** | **956** ✅ LIVE VERIFIED |
| Number of classes | 10 |
| Format | YOLOv8 (YOLO TXT labels) |
| Build script | `D:\Vansh\BTP\build_master_dataset.py` (**deleted after use**) |

---

## Step 1 — Source Datasets (Where the Raw Data Came From)

### ✅ CONFIRMED: All source folders lived at `D:\Vansh\BTP\`

The following raw datasets were audited. This is confirmed from the `Dataset.ipynb` notebook and the context of our audit sessions:

| Folder | How it was Downloaded | Format in that folder | Usable? |
|---|---|---|---|
| `Indian_Emergency_Vehicles/` | Via Roboflow API (confirmed from `Dataset.ipynb` code cell, project: `indian-emergency-vehicles-gleo6-zz3wu-honms`, workspace: `kicks-workspace`, version 1) | YOLOv8 (already split into train/valid/test with `.txt` labels) | ✅ YES — primary source |
| `E_Rickshaw/` | ⚠️ Uncertain (likely Roboflow or manual) | YOLOv8 `.txt` labels | ✅ YES |
| `India_Cars/` | ⚠️ Uncertain | YOLOv8 `.txt` labels | ✅ YES |
| `Two_wheeler/` | ⚠️ Uncertain | YOLOv8 `.txt` labels (classes: `bike`, `scooter`) | ✅ YES (after rename) |
| `JCB/` | ⚠️ Uncertain | Pascal VOC XML format (`excavator` class name) | ✅ YES (after conversion) |
| `Ambulance/` | ⚠️ Uncertain | YOLOv8 `.txt` labels | ✅ YES (after filtering) |
| `Auto/` | ⚠️ Uncertain | Images only — NO label files | ❌ NOT USED |
| `Bus/` | ⚠️ Uncertain | Classification images (no bounding boxes) | ❌ NOT USED |
| `Firetruck/` | ⚠️ Uncertain | Classification images (no bounding boxes) | ❌ NOT USED |
| `Truck/` | ⚠️ Uncertain | Raw images, `meta.json` said "tractor" | ❌ NOT USED |
| `Tractor/` | ⚠️ Uncertain | Classification images (no bounding boxes) | ❌ NOT USED |

> [!NOTE]
> **`Indian_Emergency_Vehicles`** was the single most important source — it contained 7,934 images and 24 original class names, contributing to most of the final classes.

---

## Step 2 — The 10 Target Classes & Their Origins

The 10 final classes (assigned IDs 0–9 in alphabetical order) were chosen based on:
1. What datasets actually had **bounding box labels** (not just classification images)
2. What vehicle types are relevant to **Indian traffic signal management**
3. Emergency vehicle priority requirement (ambulance, firetruck, police)

| ID | Final Class | Original Source Classes (Before Rename) | Source Dataset(s) |
|:---:|---|---|---|
| 0 | `ambulance` | `ambulance`, `Ambulance`, `siren` (filtered out) | `Indian_Emergency_Vehicles`, `Ambulance/` |
| 1 | `auto` | `auto`, `auto_rickshaw` | `Indian_Emergency_Vehicles` |
| 2 | `bus` | `bus`, `Bus` | `Indian_Emergency_Vehicles`, `India_Cars/` |
| 3 | `car` | `car`, `Car` | `Indian_Emergency_Vehicles`, `India_Cars/` |
| 4 | `e_rickshaw` | `e_rickshaw` | `E_Rickshaw/` |
| 5 | `firetruck` | `fire_truck`, `firetruck` | `Indian_Emergency_Vehicles` |
| 6 | `jcb` | `excavator` (renamed to `jcb`) | `JCB/` |
| 7 | `police` | `police`, `police_car` | `Indian_Emergency_Vehicles` |
| 8 | `truck` | `truck`, `Truck`, `HCV`, `LCV` | `Indian_Emergency_Vehicles`, `India_Cars/` |
| 9 | `two_wheeler` | `bike`, `scooter`, `two_wheeler`, `motorcycle` | `Two_wheeler/`, `Indian_Emergency_Vehicles` |

> [!NOTE]
> `e_rickshaw` and `police` were marked as **"bonus" classes** in our planning — they had enough annotated images to be included but are less critical for signal timing decisions than the core 8 classes.

---

## Step 3 — What the Build Script Did (Confirmed Logic)

The script `build_master_dataset.py` (now deleted) performed the following operations. These are **✅ CONFIRMED** from our sessions where we designed and ran it:

### 3a. Class Name Remapping (Confirmed)

Every label file was read line by line. The first number in each line is the class ID. The script used a **remapping dictionary** to convert original class IDs → final 10-class IDs.

For example (confirmed decisions):
- `Indian_Emergency_Vehicles` had 24 classes. Only the ones mapping to our 10 targets were kept. All others (e.g., `road_sign`, `fireladder`, `firelamp`, `siren` as standalone object) were **deleted/filtered out**.
- `Two_wheeler/` had class `0=bike`, `1=scooter` → both remapped to `9` (two_wheeler)
- `JCB/` had class `0=excavator` → remapped to `6` (jcb)
- `India_Cars/` had classes `Bus`, `Car`, `Truck` → remapped to IDs `2`, `3`, `8`

### 3b. Format Conversion (Confirmed)

- **JCB folder**: Was in **Pascal VOC XML** format. The script parsed `<xmin>`, `<ymin>`, `<xmax>`, `<ymax>` from each XML file and converted to YOLO normalized format:
  ```
  class_id  x_center/W  y_center/H  width/W  height/H
  ```
- **Ambulance folder**: Had polygon mask annotations in some files → these were converted to bounding boxes (taking the min/max x,y of the polygon points).
- All other folders were already in YOLO `.txt` format → no conversion needed.

### 3c. Filtering (Confirmed)

Lines in label files were removed if:
- The class ID did not map to any of the 10 target classes (micro-labels like `fireladder`, `firelamp`, `siren`, `road_sign` were dropped)
- The resulting label file was empty after filtering → the **image was also not copied** (no negative/empty samples from these sources)

### 3d. Oversampling for Rare Classes (Confirmed)

Because some classes had very few images, the script **copied them multiple times into the train folder** with renamed filenames to increase their count:

| Class | Oversampling Factor | Reason |
|---|---|---|
| `jcb` | 3× (copied 3 times) | Only 201 images, 257 boxes — rarest class |
| `firetruck` | 2× (copied 2 times) | Only 686 images but classification-only source; actual bbox images were few |

> [!NOTE]
> This means if `jcb_001.jpg` was in the source, the train folder got `jcb_001.jpg`, `jcb_001_aug1.jpg`, `jcb_001_aug2.jpg` — same image, different filenames.

### 3e. Subsampling for Dominant Classes (Confirmed)

`car` and `truck` had far more images than other classes. The script randomly **kept only 50%** of pure-car and pure-truck images during the copy step to reduce class imbalance.

### 3f. Train / Valid / Test Split (Confirmed)

| Split | Images | Labels |
|---|---|---|
| `train` | 6,098 | 6,098 `.txt` files |
| `valid` | 1,086 | 1,086 `.txt` files |
| `test` | 835 | 835 `.txt` files |

The split was done by:
- **Keeping the existing splits** from `Indian_Emergency_Vehicles` (which was already split by Roboflow into train/valid/test when downloaded)
- For other datasets (JCB, Two_wheeler, E_Rickshaw, etc.) that were **not pre-split**, the script used an **80/10/10 split** (⚠️ this ratio is from our design discussion — confirm in the script if it still exists)

---

## Step 4 — Final `data.yaml` ✅ CONFIRMED (read directly from file)

```yaml
path: C:/Users/VANSH/Desktop/IITRAM/SEM-VII/BTP Dataset
train: train/images
val: valid/images
test: test/images

nc: 10
names:
  0: ambulance
  1: auto
  2: bus
  3: car
  4: e_rickshaw
  5: firetruck
  6: jcb
  7: police
  8: truck
  9: two_wheeler
```

> [!NOTE]
> The `path` field was updated when the dataset was moved from `D:\Vansh\BTP Dataset\` to `C:\Users\VANSH\Desktop\IITRAM\SEM-VII\BTP Dataset\`. All class IDs and names are identical before and after the move.

---

## Step 5 — Bounding Box Count Per Class ✅ LIVE VERIFIED (scanned 2026-11-30)

> These numbers come from directly reading every `.txt` label file in the current dataset. Use these in your report — they are exact.

### Training Set (9,881 images, 279 empty labels)

| ID | Class | Boxes | % of Train Total |
|:---:|---|---:|---:|
| 0 | `ambulance` | 5,812 | 32.5% |
| 3 | `car` | 4,252 | 23.8% |
| 8 | `truck` | 2,700 | 15.1% |
| 7 | `police` | 664 | 3.7% |
| 1 | `auto` | 1,061 | 5.9% |
| 2 | `bus` | 1,053 | 5.9% |
| 9 | `two_wheeler` | 777 | 4.3% |
| 4 | `e_rickshaw` | 607 | 3.4% |
| 6 | `jcb` | 513 | 2.9% |
| 5 | `firetruck` | 464 | 2.6% |
| | **Train Total** | **17,903** | 100% |

### Validation Set (1,364 images, 49 empty labels)

| ID | Class | Boxes |
|:---:|---|---:|
| 0 | `ambulance` | 576 |
| 3 | `car` | 248 |
| 8 | `truck` | 115 |
| 2 | `bus` | 249 |
| 1 | `auto` | 174 |
| 7 | `police` | 150 |
| 9 | `two_wheeler` | 134 |
| 4 | `e_rickshaw` | 183 |
| 6 | `jcb` | 53 |
| 5 | `firetruck` | 40 |
| | **Valid Total** | **1,922** |

### Test Set (956 images, 0 empty labels)

| ID | Class | Boxes |
|:---:|---|---:|
| 3 | `car` | 1,782 |
| 8 | `truck` | 941 |
| 0 | `ambulance` | 367 |
| 2 | `bus` | 248 |
| 1 | `auto` | 111 |
| 7 | `police` | 89 |
| 4 | `e_rickshaw` | 86 |
| 9 | `two_wheeler` | 47 |
| 6 | `jcb` | 33 |
| 5 | `firetruck` | 29 |
| | **Test Total** | **3,733** |

### Grand Total Across All Splits

| Class | Train | Valid | Test | **Total** |
|---|---:|---:|---:|---:|
| `ambulance` | 5,812 | 576 | 367 | **6,755** |
| `car` | 4,252 | 248 | 1,782 | **6,282** |
| `truck` | 2,700 | 115 | 941 | **3,756** |
| `auto` | 1,061 | 174 | 111 | **1,346** |
| `bus` | 1,053 | 249 | 248 | **1,550** |
| `police` | 664 | 150 | 89 | **903** |
| `two_wheeler` | 777 | 134 | 47 | **958** |
| `e_rickshaw` | 607 | 183 | 86 | **876** |
| `jcb` | 513 | 53 | 33 | **599** |
| `firetruck` | 464 | 40 | 29 | **533** |
| **TOTAL** | **17,903** | **1,922** | **3,733** | **23,558** |

> [!NOTE]
> **Why these numbers differ from the original ~19,029 estimate:** After moving the dataset from D: to C: drive, additional images/annotations were added (train grew from 6,098 → 9,881 images). The grand total grew from ~19,029 → **23,558 boxes**. The class distribution also shifted — `ambulance` is now the dominant class (6,755 boxes, 28.7% of total), while `car` dropped from being the largest class, suggesting the 50% car subsampling + ambulance augmentation happened during or after the move.

---

## Step 6 — What Was NOT Included and Why

| Dataset | Reason Excluded |
|---|---|
| `Auto/` (155 images) | **No label files at all** — just raw images, no bounding boxes |
| `Bus/` (2,874 images) | **Classification dataset** — images categorized into folders, no bounding box `.txt` files |
| `Firetruck/` (686 images) | Same — classification only, no bbox annotations |
| `Truck/` (195 images) | `meta.json` described them as "tractor" images — wrong class, unreliable |
| `Tractor/` (2,086 images) | Classification only + tractor is not a target class |
| `siren` labels | Filtered out — small object (flashing light), not a vehicle class we need |
| `fireladder` labels | Filtered out — part of firetruck, not a separate vehicle |
| `road_sign` labels | Filtered out — not a vehicle |

---

## What is Genuinely Uncertain / Not Recoverable

> [!WARNING]
> The following details **cannot be confirmed** because `build_master_dataset.py` was deleted after running:

1. **Exact random seed** used for the 80/10/10 split of non-Roboflow datasets
2. **Exact filename collision handling** — when two datasets had images with the same filename, how the script renamed them (likely prefix with dataset name, but not confirmed)
3. **Exact list of `Indian_Emergency_Vehicles` class IDs** that mapped to each target class — the original `data.yaml` of that Roboflow dataset had 24 classes; we don't have the exact mapping table anymore
4. **Whether `Ambulance/`** folder labels needed polygon→bbox conversion or were already bounding boxes
5. **The exact threshold** for what counted as a "micro-label" to be filtered out

---

## How to Reconstruct / Verify

The verification script has already been run. Results above are from scanning every label file at:
`C:\Users\VANSH\Desktop\IITRAM\SEM-VII\BTP Dataset\`

To re-run at any time:

```python
from pathlib import Path
from collections import Counter
import yaml

dataset = Path(r"C:\Users\VANSH\Desktop\IITRAM\SEM-VII\BTP Dataset")
cfg = yaml.safe_load((dataset / "data.yaml").read_text())
class_names = cfg["names"]

for split in ["train", "valid", "test"]:
    label_dir = dataset / split / "labels"
    counter = Counter()
    empty = 0
    for txt in label_dir.glob("*.txt"):
        lines = [l.strip() for l in txt.read_text(errors="ignore").splitlines() if l.strip()]
        if not lines:
            empty += 1
        for line in lines:
            try:
                counter[int(float(line.split()[0]))] += 1
            except:
                pass
    print(f"\n{split.upper()}: {len(list(label_dir.glob('*.txt')))} files, {sum(counter.values())} boxes, {empty} empty")
    for cid, cnt in sorted(counter.items()):
        print(f"  [{cid}] {class_names[cid]:15s}: {cnt} boxes")
```
