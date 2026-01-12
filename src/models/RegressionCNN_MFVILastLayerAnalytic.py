import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F

class RegressionCNN_MFVILastLayerAnalytic(nn.Module):
    def __init__(self, device, noise_covariance, prior_covariance):
        super().__init__()

        self.device = device

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, stride=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=0.25)
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(in_features=3872, out_features=128)
        self.dropout2 = nn.Dropout(p=0.5)
        self.dense2 = nn.Linear(in_features=128, out_features=10, bias=False)

        self.noise_covariance = torch.tensor(noise_covariance).to(device)
        self.prior_covariance = torch.tensor(prior_covariance).to(device)

        self.posterior_mean = None
        self.posterior_covariance = None

    def phi(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = F.relu(x)
        x = self.dropout2(x)

        return x

    def forward(self, x):
        x = self.phi(x)
        x = self.dense2(x)

        return x
    
    def fit(self, X_train, y_train):
        was_training = self.training
        self.eval()

        X_train = X_train.to(self.device)
        y_train = y_train.to(self.device)

        with torch.no_grad():
            phi = self.phi(X_train)

        N, D = phi.shape
        K = 10

        noise_prec = 1.0 / self.noise_covariance
        prior_prec = 1.0 / self.prior_covariance

        phi_T_phi = phi.T @ phi
        I = torch.eye(D).to(self.device)
        A = (noise_prec * phi_T_phi) + (prior_prec * I)

        phi_T_y = phi.T @ y_train
        B = noise_prec * phi_T_y

        self.posterior_mean = torch.linalg.solve(A, B)

        diag_phi_T_phi = (phi**2).sum(dim=0)
        inv_variance = (noise_prec * diag_phi_T_phi) + prior_prec
        variances = 1.0 / inv_variance

        self.posterior_covariance = variances.unsqueeze(1).repeat(1, K)

        if was_training:
            self.train()

    def predict(self, X_new):
        was_training = self.training
        self.eval()

        with torch.no_grad():
            phi_new = self.phi(X_new)

            predictive_means = phi_new @ self.posterior_mean
            epistemic_uncertainty = phi_new.pow(2) @ self.posterior_covariance
            predictive_variances = epistemic_uncertainty + self.noise_covariance

        if was_training:
            self.train()

        return predictive_means, predictive_variances