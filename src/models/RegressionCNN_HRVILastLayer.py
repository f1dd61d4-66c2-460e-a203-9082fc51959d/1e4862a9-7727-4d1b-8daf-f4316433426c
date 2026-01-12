import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F

class RegressionCNN_HRVILastLayer(nn.Module):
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

        self.rank = 64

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
        r = self.rank

        q_m = nn.Parameter(torch.zeros(D, K, device=self.device))
        q_log_d = nn.Parameter(torch.zeros(D, K, device=self.device))
        q_V = nn.Parameter(torch.randn(D, r, K, device=self.device) * 0.01)

        optimiser = torch.optim.Adam([q_m, q_log_d, q_V], lr=0.01)

        phi_sq_sum = (phi**2).sum(dim=0)
        eye_r = torch.eye(r, device=self.device).unsqueeze(0)

        # Not vectorised
        # for _ in range(1000):
        #     optimiser.zero_grad()
        # 
        #     d = torch.exp(q_log_d)
        #     d_sq = d**2
        # 
        #     total_loss = 0
        # 
        #     for k in range(K):
        #         m_k = q_m[:, k]
        #         d_k = d[:, k]
        #         d_sq_k = d_sq[:, k]
        #         V_k = q_V[:, :, k]
        #         y_k = y_train[:, k]
        # 
        #         residual = y_k - phi @ m_k
        #         mse_term = (residual**2).sum()
        #         diag_trace = (phi_sq_sum * d_sq_k).sum()
        #         lowrank_trace = (phi @ V_k).pow(2).sum()
        # 
        #         exp_ll = -0.5 / self.noise_covariance * (mse_term + diag_trace + lowrank_trace)
        #         exp_ll -= 0.5 * N * torch.log(2 * torch.pi * self.noise_covariance)
        # 
        #         trace_term = (d_sq_k.sum() + V_k.pow(2).sum() + m_k.pow(2).sum()) / self.prior_covariance
        # 
        #         V_tilde = V_k / d_k.unsqueeze(1)
        #         M = V_tilde.T @ V_tilde
        #         log_det_Sigma = 2 * torch.log(d_k).sum() + torch.logdet(torch.eye(r, device=self.device) + M)
        # 
        #         kl = 0.5 * (trace_term - D + D * torch.log(self.prior_covariance) - log_det_Sigma)
        # 
        #         total_loss += -exp_ll + kl
        # 
        #     total_loss.backward()
        #     optimiser.step()

        for _ in tqdm(range(1000)):
            optimiser.zero_grad()

            d = torch.exp(q_log_d)
            d_sq = d**2

            mse = (y_train - (phi @ q_m)).pow(2).sum()
            diag_trace = (phi_sq_sum.unsqueeze(1) * d_sq).sum()
            lowrank_trace = (phi @ q_V.reshape(D, r * K)).pow(2).sum()

            exp_ll = -0.5 / self.noise_covariance * (mse + diag_trace + lowrank_trace)
            exp_ll -= 0.5 * N * K * torch.log(2 * torch.pi * self.noise_covariance)

            trace_term = (d_sq.sum() + q_V.pow(2).sum() + q_m.pow(2).sum()) / self.prior_covariance
            
            V_tilde = (q_V / d.unsqueeze(1)).permute(2, 0, 1)
            M = torch.bmm(V_tilde.transpose(1, 2), V_tilde)
            log_det = 2 * q_log_d.sum() + torch.logdet(eye_r + M).sum()

            kl = 0.5 * (trace_term - D * K + D * K * torch.log(self.prior_covariance) - log_det)

            (-exp_ll + kl).backward()
            optimiser.step()

        self.posterior_mean = q_m.detach()
        self.posterior_d = torch.exp(q_log_d).detach()
        self.posterior_V = q_V.detach()

        if was_training:
            self.train()

    def predict(self, X_new):
        was_training = self.training
        self.eval()

        # Not vectorised:
        # with torch.no_grad():
        #     phi_new = self.phi(X_new)
        # 
        # pred_means = phi_new @ self.posterior_mean
        # pred_vars = torch.zeros(phi_new.shape[0], 10)
        # 
        # for k in range(10):
        #     d_sq_k = self.posterior_d[:, k]**2
        #     V_k = self.posterior_V[:, :, k]
        # 
        #     diag_term = (phi_new**2) @ d_sq_k
        #     lowrank_term = (phi_new @ V_k).pow(2).sum(dim=1)
        # 
        #     pred_vars[:, k] = self.noise_covariance + diag_term + lowrank_term

        with torch.no_grad():
            phi_new = self.phi(X_new)
            N, D = phi_new.shape
            K = self.posterior_mean.shape[1]

            pred_means = phi_new @ self.posterior_mean
            
            phi_V_flat = phi_new @ self.posterior_V.reshape(D, -1)
            lowrank_var = phi_V_flat.view(N, self.rank, K).pow(2).sum(dim=1)
            
            pred_vars = self.noise_covariance + (phi_new.pow(2) @ self.posterior_d.pow(2)) + lowrank_var

        if was_training:
            self.train()

        return pred_means, pred_vars