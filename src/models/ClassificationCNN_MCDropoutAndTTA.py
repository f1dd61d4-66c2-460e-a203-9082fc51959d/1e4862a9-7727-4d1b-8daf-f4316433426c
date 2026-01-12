import torch
import torch.nn as nn
import torch.nn.functional as F

class ClassificationCNN_MCDropoutAndTTA(nn.Module):
    def __init__(self, device):
        super().__init__()

        self.device = device

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, stride=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(in_features=3872, out_features=128)
        self.dense2 = nn.Linear(in_features=128, out_features=10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = F.dropout(x, p=0.25, training=True)
        x = self.flatten(x)
        x = self.dense1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=True)
        x = self.dense2(x)

        return x

    def forward_stochastic(self, x, num_samples):
        all_logits = torch.zeros((num_samples, x.shape[0], 10), device=x.device)

        with torch.no_grad():
            for i in range(num_samples):
                x_perturbed = x + torch.randn_like(x) * 0.05
                all_logits[i] = self.forward(x_perturbed)

        return all_logits