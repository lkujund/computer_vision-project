import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image

class MyDataset(Dataset):
    def __init__(self, images_dir, labels_dir, num_cells=14, num_classes=5, transform=None):
        self.image_paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
        self.labels_dir = labels_dir
        self.num_cells = num_cells
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label_path = os.path.join(
            self.labels_dir,
            os.path.basename(image_path).replace(".jpg", ".txt")
        )

        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        grid_target = torch.zeros(
            (self.num_cells, self.num_cells, 5 + self.num_classes)
        )

        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    class_id, x, y, w, h = map(float, line.split())

                    row = int(self.num_cells * y)
                    col = int(self.num_cells * x)

                    if grid_target[row, col, 4] == 1:
                        continue

                    x_cell = self.num_cells * x - col
                    y_cell = self.num_cells * y - row

                    grid_target[row, col, :4] = torch.tensor([x_cell, y_cell, w, h])
                    grid_target[row, col, 4] = 1
                    grid_target[row, col, 5 + int(class_id)] = 1

        return image, grid_target