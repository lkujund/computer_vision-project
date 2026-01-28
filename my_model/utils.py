import torch

def nms(detections, iou_thresh=0.5):
    keep = []
    dets = sorted(detections, key=lambda d: d["conf"], reverse=True)

    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [
            d for d in dets
            if iou_xyxy([best["x1"], best["y1"], best["x2"], best["y2"]],
                        [d["x1"], d["y1"], d["x2"], d["y2"]]) < iou_thresh
        ]
    return keep

def iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    return inter_area / (area_a + area_b - inter_area + 1e-6)



def decode_grid_predictions(grid_pred, conf_threshold=0.05):
    S = grid_pred.shape[0]
    C = grid_pred.shape[2] - 5
    detections = []

    for row in range(S):
        for col in range(S):
            obj_prob = torch.sigmoid(grid_pred[row, col, 4]).item()
            if obj_prob < conf_threshold:
                continue

            x_cell = torch.sigmoid(grid_pred[row, col, 0]).item()
            y_cell = torch.sigmoid(grid_pred[row, col, 1]).item()
            w      = torch.sigmoid(grid_pred[row, col, 2]).item()
            h      = torch.sigmoid(grid_pred[row, col, 3]).item()

            cls_logits = grid_pred[row, col, 5:5+C]
            cls_probs = torch.softmax(cls_logits, dim=0)
            class_id = int(torch.argmax(cls_probs).item())
            cls_prob = cls_probs[class_id].item()

            score = obj_prob * cls_prob

            cx = (col + x_cell) / S
            cy = (row + y_cell) / S

            x1 = max(0.0, min(1.0, cx - w / 2))
            y1 = max(0.0, min(1.0, cy - h / 2))
            x2 = max(0.0, min(1.0, cx + w / 2))
            y2 = max(0.0, min(1.0, cy + h / 2))

            detections.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                               "conf": score, "cls": class_id})

    detections.sort(key=lambda d: d["conf"], reverse=True)
    final = []
    for c in range(5):
        cls_dets = [d for d in detections if d["cls"] == c]
        final.extend(nms(cls_dets, iou_thresh=0.5))

    final.sort(key=lambda d: d["conf"], reverse=True)
    return final


def extract_ground_truth(grid_target):
    S = grid_target.shape[0]
    gt = []

    for row in range(S):
        for col in range(S):
            if grid_target[row, col, 4].item() != 1:
                continue

            x_cell, y_cell, w, h = grid_target[row, col, :4].tolist()
            class_id = int(torch.argmax(grid_target[row, col, 5:]).item())

            cx = (col + x_cell) / S
            cy = (row + y_cell) / S

            gt.append({
                "x1": cx - w / 2, "y1": cy - h / 2,
                "x2": cx + w / 2, "y2": cy + h / 2,
                "cls": class_id
            })

    return gt
