import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F

class RegressionCNN_MFVILastLayerApprox(nn.Module):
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

        q_m = nn.Parameter(torch.zeros(D, K).to(self.device))
        q_log_s = nn.Parameter(torch.full((D, K), -0.5).to(self.device))

        optimiser = torch.optim.Adam([q_m, q_log_s], lr=0.01)

        for _ in tqdm(range(1000)):
            optimiser.zero_grad()
            q_s = torch.exp(q_log_s)
            q_s_sq = q_s.pow(2)

            y_hat = phi @ q_m
            y_diff = (y_train - y_hat).pow(2).sum()

            term2 = (phi.pow(2) @ q_s_sq).sum()

            expected_log_lik_term = (0.5 * (1/self.noise_covariance) * (y_diff + term2)) + (0.5 * N * K * torch.log(2 * torch.pi * self.noise_covariance))

            s_sq = self.prior_covariance
            kl_term = 0.5 * ((q_s_sq / s_sq) + (q_m.pow(2) / s_sq) - 1 + torch.log(s_sq) - torch.log(q_s_sq)).sum()

            loss = expected_log_lik_term + kl_term
            loss.backward()
            optimiser.step()

        self.posterior_mean = q_m.detach()
        self.posterior_covariance = torch.exp(q_log_s).detach().pow(2)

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