import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import requests
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel

DATASET_URL = "https://huggingface.co/datasets/Serrelab/hmdb51/resolve/main"
BACKBONE_ID = "facebook/dinov2-base"
SPLIT_SEED = 3133
VAL_FOLDS = 5
FENCING_TRAIN_DUP = "fencing/Die_Another_Day_-_Fencing_Scene_Part_1_[HD]_avi_fencing_u_cm_np2_fr_goo_2.avi"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --- 1. Tải dữ liệu & chia split theo nguồn phim ---

def download_dataset(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Already have {dest.name}, skip downloading.")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=(20, 180)) as response:
        response.raise_for_status()
        with dest.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    return dest


def extract_rar(src: Path, dest: Path) -> None:
    marker = dest / ".done"
    if marker.is_file():
        return
    if sys.platform == "win32":
        command = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe")
    else:
        command = shutil.which("bsdtar")
        if command is None:
            raise RuntimeError("Install bsdtar (libarchive-tools) before extracting HMDB51 archives.")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([command, "-xf", str(src), "-C", str(dest)], check=True)
    marker.touch()


def source_key(raw_source: str) -> str:
    text = unicodedata.normalize("NFKC", raw_source).casefold().strip()
    text = re.sub(r"(?:[_ .-]+(?:part|pt)?\d+)+$", "", text)
    cleaned = "".join(c for c in text if c.isalnum())
    return cleaned or "".join(c for c in raw_source.casefold() if c.isalnum())


def read_split_index(split_root: Path, split_id: int) -> pd.DataFrame:
    records = []
    suffix = f"_test_split{split_id}.txt"
    for split_file in sorted(split_root.rglob(f"*{suffix}")):
        label = split_file.name.removesuffix(suffix)
        pattern = re.compile(
            rf"(?P<source>.+)_{re.escape(label)}_(?P<visible>[^_]+)_(?P<camera>[^_]+)"
            rf"_(?P<people>[^_]+)_(?P<view>[^_]+)_(?P<quality>[^_]+)_\d+\.avi",
            re.IGNORECASE,
        )
        for line in split_file.read_text(encoding="cp1252").splitlines():
            filename, flag = line.rsplit(maxsplit=1)
            rec = pattern.fullmatch(filename).groupdict()
            records.append(
                {
                    **rec,
                    "class_name": label,
                    "official_flag": int(flag),
                    "source_key": source_key(rec["source"]),
                    "clip_id": f"{label}/{filename}",
                }
            )
    return pd.DataFrame(records)


def split_train_val_by_source(df: pd.DataFrame) -> pd.DataFrame:
    train_pool = df[df.official_flag == 1].reset_index(drop=True)
    test = df[df.official_flag == 2].assign(split="test")

    splitter = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    train_idx, val_idx = next(splitter.split(train_pool, train_pool.label_id, train_pool.source_key))

    train = train_pool.iloc[train_idx].assign(split="train")
    val = train_pool.iloc[val_idx].assign(split="val")
    return pd.concat([train, val, test], ignore_index=True).sort_values(["split", "label_id", "clip_id"])


def prepare_hmdb51(root: Path, split: int = 1) -> tuple[pd.DataFrame, list[str]]:
    manifest_path = root / f"manifest_split{split}.csv"
    if manifest_path.is_file():
        df = pd.read_csv(manifest_path)
        return df, sorted(df.class_name.unique())

    archives, data = root / "archives", root / "data"
    split_rar = download_dataset(f"{DATASET_URL}/test_train_splits.rar", archives / "test_train_splits.rar")
    video_rar = download_dataset(f"{DATASET_URL}/hmdb51_org.rar", archives / "hmdb51_org.rar")

    split_root, class_rars, video_root = data / "official_splits", data / "class_archives", data / "videos"
    extract_rar(split_rar, split_root)
    extract_rar(video_rar, class_rars)

    df = read_split_index(split_root, split)
    classes = sorted(df.class_name.unique())
    rar_by_name = {p.name: p for p in class_rars.rglob("*.rar")}
    for label in classes:
        extract_rar(rar_by_name[f"{label}.rar"], video_root / label)

    video_paths = {f"{c}/{p.name}": str(p.resolve()) for c in classes for p in (video_root / c).rglob("*.avi")}
    df = df[df.official_flag.isin([1, 2])].copy()
    if split == 1:
        df = df[df.clip_id != FENCING_TRAIN_DUP]  # loại 1 bản trùng train/test đã biết ở split 1
    df["path"] = df.clip_id.map(video_paths)
    df["label_id"] = df.class_name.map({c: i for i, c in enumerate(classes)}).astype(int)

    manifest = split_train_val_by_source(df)
    manifest.to_csv(manifest_path, index=False)
    print(f"Saved {manifest_path} | {manifest.split.value_counts().to_dict()}")
    return manifest, classes


# --- 2. Đọc video, tiền xử lý ảnh & cache đặc trưng DINOv2 ---

def read_frames(video_path: str | Path) -> list[np.ndarray]:
    with av.open(str(video_path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def sample_indices(num_frames: int, n: int = 16) -> np.ndarray:
    return np.linspace(0, num_frames - 1, n).round().astype(np.int64)


def preprocess_frames(frames: list[np.ndarray], short_side: int = 256, crop: int = 224) -> torch.Tensor:
    h, w = frames[0].shape[:2]
    scale = short_side / min(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    top, left = (new_h - crop) // 2, (new_w - crop) // 2

    cropped = np.stack([
        cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_LINEAR)[top : top + crop, left : left + crop]
        for f in frames
    ])
    pixels = torch.from_numpy(cropped).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std

# Để tăng tốc huấn luyện ta lấy sample 16 ảnh rồi tính feature bằng Dinov2 trước
@torch.inference_mode()
def build_feature_cache(
    manifest: pd.DataFrame,
    cache_dir: Path,
    split_name: str,
    n: int = 16,
    batch_size: int = 16,
    device: str = "cuda",
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{split_name}_n{n}.pt"
    if out_path.is_file():
        print(f"Already have {out_path.name}, skip caching.")
        return out_path

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    backbone = AutoModel.from_pretrained(BACKBONE_ID).requires_grad_(False).eval().to(dev)
    rows = manifest[manifest.split == split_name].reset_index(drop=True)

    all_cls, all_patch, all_labels, all_ids, all_counts = [], [], [], [], []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        frames = read_frames(row.path)
        idx = sample_indices(len(frames), n)
        pixels = preprocess_frames([frames[j] for j in idx])

        cls_list, patch_list = [], []
        for chunk in pixels.split(batch_size):
            tokens = backbone(pixel_values=chunk.to(dev)).last_hidden_state
            cls_list.append(tokens[:, 0].cpu().half())
            patch_list.append(tokens[:, 1:].mean(dim=1).cpu().half())

        all_cls.append(torch.cat(cls_list))
        all_patch.append(torch.cat(patch_list))
        all_labels.append(int(row.label_id))
        all_ids.append(row.clip_id)
        all_counts.append(len(frames))
        if i % 200 == 0 or i == len(rows):
            print(f"[{split_name}] cached {i}/{len(rows)} clips", flush=True)

    torch.save(
        {
            "cls": torch.stack(all_cls),              # (num_clips, N, 768) float16
            "patch_mean": torch.stack(all_patch),     # (num_clips, N, 768) float16
            "labels": torch.tensor(all_labels, dtype=torch.long),
            "clip_ids": all_ids,
            "frame_counts": all_counts,
        },
        out_path,
    )
    print(f"Saved cache: {out_path}")
    return out_path
