"""
검색 품질 정량 평가 (2026-12-05 추가)

정답 기준: Roboflow 데이터셋의 사람 라벨(9개 의류 클래스, polygon → bbox).
- 인덱스 항목(YOLO가 train 이미지에서 잘라낸 1,517개)의 정답 클래스는
  같은 이미지의 라벨 박스 중 IoU가 가장 큰 것(≥ 0.5)으로 정한다. 매칭되지 않은
  항목은 어떤 질의에도 정답이 아닌 것으로 센다(보수적).
- 텍스트 검색: 클래스마다 "a photo of a {class}" 질의 → Precision@K, AP(전체 순위).
- 이미지 검색: valid/test 이미지의 라벨 박스를 잘라 질의로 사용(인덱스와 분리된
  데이터) → 같은 클래스가 상위 K에 있는 비율(P@K), 하나라도 있는지(Hit@K).
- 여백 비교: 인덱스와 질의를 모두 padding 0% / 10%로 만들어 같은 조건에서 비교.

실행: python week4/src/evaluate_retrieval.py  (결과는 week4/eval/ 에 저장)
"""
import os
import sys
import glob
import json
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_config, crop_with_padding, load_clip_model, normalize_vector  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "week3", "data")
OUT_DIR = os.path.join(ROOT, "week4", "eval")
NAMES = ['coat', 'dress', 'jacket', 'pants', 'shirt', 'shoes', 'shorts', 'skirt', 't-shirt']
KS = (1, 5, 10)


def read_labels(label_path, w, h):
    """YOLO polygon/bbox 라벨 → [(class_idx, (x1, y1, x2, y2)), ...] 픽셀 좌표."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if len(v) < 5:
                continue
            c, nums = int(v[0]), list(map(float, v[1:]))
            if len(nums) == 4:  # cx cy bw bh
                cx, cy, bw, bh = nums
                x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            else:
                xs, ys = nums[0::2], nums[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            boxes.append((c, (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))))
    return boxes


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def embed_images(crops, processor, model, device, bs=32):
    out = []
    for i in range(0, len(crops), bs):
        pil = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[i:i + bs]]
        inputs = processor(images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        out.append(f.cpu().numpy().astype(np.float32))
    return normalize_vector(np.concatenate(out))


def embed_texts(texts, processor, model, device):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        f = model.get_text_features(**inputs)
    return normalize_vector(f.cpu().numpy().astype(np.float32))


def average_precision(rel_sorted):
    hits, s = 0, 0.0
    for i, r in enumerate(rel_sorted, 1):
        if r:
            hits += 1
            s += hits / i
    return s / hits if hits else 0.0


def main():
    t0 = time.time()
    cfg = load_config()
    meta = json.load(open(os.path.abspath(cfg["paths"]["metadata_save_path"]), encoding="utf-8"))
    processor, model, device = load_clip_model(cfg["clip"]["model_name"])

    # ---- 1. 인덱스 항목의 정답 클래스 + padding별 crop ----
    gt = np.full(len(meta), -1)
    idx_crops = {0.0: [], 0.10: []}
    img_cache = {}
    for i, m in enumerate(meta):
        fn = m["filename"]
        img = img_cache.get(fn)
        if img is None:
            img = cv2.imread(os.path.join(DATA, "train", "images", fn))
            img_cache = {fn: img}
        h, w = img.shape[:2]
        labels = read_labels(os.path.join(DATA, "train", "labels", os.path.splitext(fn)[0] + ".txt"), w, h)
        best = max(labels, key=lambda lb: iou(lb[1], m["bbox"]), default=None)
        if best is not None and iou(best[1], m["bbox"]) >= 0.5:
            gt[i] = best[0]
        for p in idx_crops:
            c = crop_with_padding(img, m["bbox"], padding_ratio=p)
            idx_crops[p].append(c if c.size else img)
    matched = int((gt >= 0).sum())
    yolo_agree = int(sum(1 for i, m in enumerate(meta) if gt[i] >= 0 and NAMES[gt[i]] == m["class_name"]))
    print(f"[1] 인덱스 {len(meta)}개 중 라벨 매칭 {matched}개, YOLO 클래스 일치 {yolo_agree}개")

    idx_vecs = {p: embed_images(c, processor, model, device) for p, c in idx_crops.items()}
    print(f"    인덱스 임베딩 완료 ({time.time() - t0:.0f}s)")

    # ---- 2. 텍스트 검색 (padding 10% 인덱스 = 서비스 설정) ----
    queries = [f"a photo of a {n}" for n in NAMES]
    tq = embed_texts(queries, processor, model, device)
    sims = tq @ idx_vecs[0.10].T
    text_rows = []
    for c, q in enumerate(queries):
        order = np.argsort(-sims[c])
        rel = (gt[order] == c)
        n_rel = int((gt == c).sum())
        text_rows.append({
            "class": NAMES[c], "n_relevant": n_rel,
            **{f"P@{k}": float(rel[:k].mean()) for k in KS},
            "AP": average_precision(rel),
            "top1_cos": float(sims[c, order[0]]),
        })
    # 인덱스에 정답이 하나도 없는 클래스(train 라벨에 없는 shoes)는 평균에서 제외
    valid_rows = [r for r in text_rows if r["n_relevant"] > 0]
    text_summary = {
        "n_classes": len(valid_rows),
        "excluded": [r["class"] for r in text_rows if r["n_relevant"] == 0],
        **{f"P@{k}": float(np.mean([r[f"P@{k}"] for r in valid_rows])) for k in KS},
        "mAP": float(np.mean([r["AP"] for r in valid_rows])),
        "mean_top1_cos": float(np.mean([r["top1_cos"] for r in valid_rows])),
    }
    print("[2] 텍스트:", json.dumps(text_summary, ensure_ascii=False))

    # ---- 3. 이미지 검색 (valid+test 라벨 박스 질의, padding 0 vs 10) ----
    q_cls, q_crops = [], {0.0: [], 0.10: []}
    for split in ("valid", "test"):
        for ip in sorted(glob.glob(os.path.join(DATA, split, "images", "*.jpg"))):
            img = cv2.imread(ip)
            if img is None:
                continue
            h, w = img.shape[:2]
            lp = os.path.join(DATA, split, "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
            for c, box in read_labels(lp, w, h):
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                q_cls.append(c)
                for p in q_crops:
                    q_crops[p].append(crop_with_padding(img, box, padding_ratio=p))
    q_cls = np.array(q_cls)
    image_results = {}
    for p in q_crops:
        qv = embed_images(q_crops[p], processor, model, device)
        s = qv @ idx_vecs[p].T
        order = np.argsort(-s, axis=1)[:, :max(KS)]
        rel = gt[order] == q_cls[:, None]
        per_class = {}
        for c in range(len(NAMES)):
            mask = q_cls == c
            if mask.any():
                per_class[NAMES[c]] = {"n": int(mask.sum()), "P@5": float(rel[mask, :5].mean())}
        image_results[f"padding_{int(p * 100)}"] = {
            "n_queries": int(len(q_cls)),
            **{f"P@{k}": float(rel[:, :k].mean()) for k in KS},
            "Hit@5": float(rel[:, :5].any(axis=1).mean()),  # = Recall@5 (이미지 검색 문헌의 정의)
            "Hit@10": float(rel[:, :10].any(axis=1).mean()),
            "mean_top1_cos": float(s.max(axis=1).mean()),
            "per_class": per_class,
        }
        print(f"[3] 이미지 padding {int(p * 100)}%:", {k: round(v, 4) for k, v in image_results[f'padding_{int(p * 100)}'].items() if isinstance(v, float)})

    os.makedirs(OUT_DIR, exist_ok=True)
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "ground_truth": "Roboflow 사람 라벨(9클래스), 인덱스 항목은 IoU≥0.5 매칭",
        "index": {"n_items": len(meta), "label_matched": matched, "yolo_class_agree": yolo_agree},
        "text": {"queries": queries, "summary": text_summary, "per_class": text_rows},
        "image": image_results,
        "device": device, "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "retrieval_eval.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(OUT_DIR, "retrieval_eval.json"))


if __name__ == "__main__":
    main()
