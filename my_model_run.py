from cv2 import transform
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import os
from my_model.eval import evaluate_map50
from my_model.my_model import MyModel
from my_model.my_loss_func import MyLossFunc
from my_model.my_dataset import MyDataset
from my_model.infer import infer_and_show

def train(epochs=30, batch_size=4, img_size=640):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])

    dataset = MyDataset(
        images_dir="dataset/train/images",
        labels_dir="dataset/train/labels",
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    model = MyModel(num_classes=5, num_cells=14).to(device)
    loss_fn = MyLossFunc(num_classes=5)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        box_sum = obj_sum = cls_sum = 0.0

        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            preds = model(images)
            loss, parts = loss_fn(preds, targets, return_components=True)

            box_sum += parts["box"].item()
            obj_sum += parts["obj"].item()
            cls_sum += parts["cls"].item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        n = len(loader)
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"total: {total_loss/n:.1f} | "
            f"box: {box_sum/n:.1f} | "
            f"obj: {obj_sum/n:.1f} | "
            f"cls: {cls_sum/n:.1f}"
        )
        torch.save(model.state_dict(), "my_model/my_model_last.pth") 

    torch.save(model.state_dict(), "my_model/my_model.pth")
    return model

if __name__ == "__main__":
    if not os.path.exists("my_model/my_model_last.pth"):
        model = train(epochs=30, batch_size=16, img_size=320)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = MyModel(num_classes=5, num_cells=14).to(device)
        model.load_state_dict(torch.load("my_model/my_model_last.pth"))
        model.eval()

        from torchvision import transforms
        from my_model.my_dataset import MyDataset
        from my_model.eval import evaluate_map50

        transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor()
        ])

        test_dataset = MyDataset(
            images_dir="dataset/valid/images",
            labels_dir="dataset/valid/labels",
            num_cells=14,
            num_classes=5,
            transform=transform
        )

        map50, precision, recall, ap_per_class = evaluate_map50(
            model, test_dataset, num_classes=5,
            conf_threshold=0.05, iou_threshold=0.5
        )

        print("mAP@0.5:", round(map50, 3))
        print("Precision:", round(precision, 3))
        print("Recall:", round(recall, 3))
        print("AP per class:", [round(x, 3) for x in ap_per_class])

        # infer_and_show(
        #     model,
        #     image_path="dataset/test/images/aguanambi-1000_png_jpg.rf.7179a0df58ad6448028bc5bc21dca41e.jpg",
        #     conf_threshold=0.3   # start at 0.3 for this simple model
        # )