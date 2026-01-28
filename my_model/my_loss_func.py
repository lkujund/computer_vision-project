import torch
import torch.nn as nn
import torch.nn.functional as F

class MyLossFunc(nn.Module):
    def __init__(self, num_classes=5, box_weight=5.0, background_weight=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.box_weight = box_weight
        self.background_weight = background_weight

    def forward(self, predictions, targets, return_components=False):
        pred = predictions.reshape(-1, 5 + self.num_classes)
        tgt  = targets.reshape(-1, 5 + self.num_classes)

        pred_xy = torch.sigmoid(pred[:, 0:2])
        pred_wh = torch.sigmoid(pred[:, 2:4])
        pred_xywh = torch.cat([pred_xy, pred_wh], dim=1)
        pred_obj  = pred[:, 4]
        pred_cls  = pred[:, 5:]

        tgt_xywh = tgt[:, 0:4]
        tgt_obj  = tgt[:, 4]
        tgt_cls_onehot = tgt[:, 5:]

        has_obj = (tgt_obj == 1)
        no_obj  = (tgt_obj == 0)

        # box loss
        if has_obj.any():
            pred_xy = pred_xywh[has_obj][:, 0:2].clone()
            pred_wh = pred_xywh[has_obj][:, 2:4].clone()
            tgt_xy  = tgt_xywh[has_obj][:, 0:2].clone()
            tgt_wh  = tgt_xywh[has_obj][:, 2:4].clone()

            pred_wh_sqrt = torch.sqrt(torch.clamp(pred_wh, min=1e-6))
            tgt_wh_sqrt  = torch.sqrt(torch.clamp(tgt_wh,  min=1e-6))

            box_loss = F.mse_loss(
                torch.cat([pred_xy, pred_wh_sqrt], dim=1),
                torch.cat([tgt_xy,  tgt_wh_sqrt],  dim=1),
                reduction="sum"
            )
        else:
            box_loss = torch.tensor(0.0, device=predictions.device)

        # obj
        obj_loss_all = F.binary_cross_entropy_with_logits(pred_obj, tgt_obj, reduction="none")
        obj_loss = obj_loss_all[has_obj].sum() + self.background_weight * obj_loss_all[no_obj].sum()

        # cls loss
        if has_obj.any():
            tgt_class_id = torch.argmax(tgt_cls_onehot[has_obj], dim=1)
            class_loss = F.cross_entropy(pred_cls[has_obj].clone(), tgt_class_id, reduction="sum")
        else:
            class_loss = torch.tensor(0.0, device=predictions.device)

        total_loss = self.box_weight * box_loss + obj_loss + class_loss

        if return_components:
            return total_loss, {
                "box": box_loss.detach(),
                "obj": obj_loss.detach(),
                "cls": class_loss.detach(),
            }

        return total_loss