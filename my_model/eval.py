import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from my_model.utils import (
    iou_xyxy,
    decode_grid_predictions,
    extract_ground_truth
)

def average_precision_from_pr(precisions, recalls):
    if len(precisions) == 0:
        return 0.0

    pairs = sorted(zip(recalls, precisions), key=lambda x: x[0])
    recalls_sorted = [p[0] for p in pairs]
    precisions_sorted = [p[1] for p in pairs]

    for i in range(len(precisions_sorted) - 2, -1, -1):
        precisions_sorted[i] = max(precisions_sorted[i], precisions_sorted[i + 1])

    ap = 0.0
    prev_r = 0.0
    for r, p in zip(recalls_sorted, precisions_sorted):
        ap += p * max(0.0, r - prev_r)
        prev_r = r
    return ap


def evaluate_map50(model, dataset, num_classes=5, conf_threshold=0.05, iou_threshold=0.5):
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    dets_by_class = [[] for _ in range(num_classes)]
    gts_by_class  = [[] for _ in range(num_classes)] 

    model.eval()
    with torch.no_grad():
        for image_id, (img, grid_target) in enumerate(loader):
            img = img.to(device)
            grid_target = grid_target[0]

            grid_pred = model(img)[0].detach().cpu()

            dets = decode_grid_predictions(grid_pred, conf_threshold=conf_threshold)
            gts  = extract_ground_truth(grid_target)

            for g in gts:
                gts_by_class[g["cls"]].append({**g, "image_id": image_id})
            for d in dets:
                dets_by_class[d["cls"]].append({**d, "image_id": image_id})

    ap_per_class = []
    total_TP = total_FP = total_FN = 0

    for cls in range(num_classes):
        dets = dets_by_class[cls]
        gts  = gts_by_class[cls]

        if len(gts) == 0:
            ap_per_class.append(0.0)
            continue

        dets.sort(key=lambda d: d["conf"], reverse=True)

        gt_by_image = {}
        for i, g in enumerate(gts):
            gt_by_image.setdefault(g["image_id"], []).append((i, g))

        matched = [False] * len(gts)

        tp_flags, fp_flags = [], []

        for d in dets:
            candidates = gt_by_image.get(d["image_id"], [])
            best_iou, best_gt_idx = 0.0, -1

            for global_i, g in candidates:
                if matched[global_i]:
                    continue
                iou = iou_xyxy([d["x1"], d["y1"], d["x2"], d["y2"]],
                               [g["x1"], g["y1"], g["x2"], g["y2"]])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = global_i

            if best_iou >= iou_threshold and best_gt_idx != -1:
                matched[best_gt_idx] = True
                tp_flags.append(1); fp_flags.append(0)
            else:
                tp_flags.append(0); fp_flags.append(1)

        tp_cum = fp_cum = 0
        precisions, recalls = [], []
        for tp, fp in zip(tp_flags, fp_flags):
            tp_cum += tp
            fp_cum += fp
            precisions.append(tp_cum / (tp_cum + fp_cum + 1e-6))
            recalls.append(tp_cum / (len(gts) + 1e-6))

        ap = average_precision_from_pr(precisions, recalls)
        ap_per_class.append(ap)

        TP = sum(tp_flags)
        FP = sum(fp_flags)
        FN = len(gts) - sum(matched)
        total_TP += TP; total_FP += FP; total_FN += FN

    overall_precision = total_TP / (total_TP + total_FP + 1e-6)
    overall_recall    = total_TP / (total_TP + total_FN + 1e-6)
    map50 = sum(ap_per_class) / num_classes
    return map50, overall_precision, overall_recall, ap_per_class
