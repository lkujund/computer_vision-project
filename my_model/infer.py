import cv2
import torch
from PIL import Image
from torchvision import transforms

from my_model.utils import decode_grid_predictions

classes = ["bicycle", "bus", "car", "motorbike", "person"]

def draw_predictions(image_bgr, detections):
    h, w = image_bgr.shape[:2]

    for d in detections:
        x1 = int(d["x1"] * w)
        y1 = int(d["y1"] * h)
        x2 = int(d["x2"] * w)
        y2 = int(d["y2"] * h)

        label = f"{classes[d['cls']]} {d['conf']:.2f}"

        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image_bgr,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return image_bgr


def infer_and_show(model, image_path, conf_threshold=0.5, img_size=640):
    device = next(model.parameters()).device
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])

    pil_img = Image.open(image_path).convert("RGB")
    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        grid_pred = model(img_tensor)[0].detach().cpu()

    detections = decode_grid_predictions(grid_pred, conf_threshold=conf_threshold)

    image_bgr = cv2.imread(image_path)
    image_bgr = draw_predictions(image_bgr, detections)

    cv2.imshow("MyModel Predictions", image_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()