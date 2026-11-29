"""PyTorch port of the baseline CNN from Jian et al. 2020 (BaselineModel.py defaults)."""

import torch.nn as nn


class BaselineCNN(nn.Module):
    def __init__(self, n_classes, slice_len=198, n_blocks=5, filters=128,
                 batch_norm=False, dropout=0.0):
        super().__init__()
        layers, c_in, t = [], 2, slice_len
        for _ in range(n_blocks):
            layers += [nn.Conv1d(c_in, filters, 7, padding="same"), nn.ReLU(),
                       nn.Conv1d(filters, filters, 5, padding="same")]
            if batch_norm:
                layers.append(nn.BatchNorm1d(filters))
            layers += [nn.ReLU(), nn.MaxPool1d(2)]
            c_in, t = filters, t // 2          # 198 -> 99 -> 49 -> 24 -> 12 -> 6
        self.features = nn.Sequential(*layers)
        head = [nn.Flatten(), nn.Linear(filters * t, 256), nn.ReLU()]
        if dropout:
            head.append(nn.Dropout(dropout))
        head += [nn.Linear(256, 128), nn.ReLU()]
        if dropout:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(128, n_classes))  # logits; softmax applied in loss / eval
        self.classifier = nn.Sequential(*head)
        self.flatten_size = filters * t

    def forward(self, x):                        # x: (batch, 2, 198)
        return self.classifier(self.features(x))
