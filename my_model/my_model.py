import torch
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, num_classes=5, num_cells=14):
        super().__init__()
        self.num_cells = num_cells
        self.num_classes = num_classes
        self.values_per_cell = 5 + num_classes

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.shrink = nn.AdaptiveAvgPool2d((14, 14))

        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(128 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_cells * num_cells * self.values_per_cell)

    def forward(self, images):
        b = images.size(0)
        x = self.feature_extractor(images)
        x = self.shrink(x)
        x = x.reshape(b, -1)

        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)

        return x.reshape(b, self.num_cells, self.num_cells, self.values_per_cell)