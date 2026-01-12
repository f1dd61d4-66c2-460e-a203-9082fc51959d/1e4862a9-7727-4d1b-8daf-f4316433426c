import torch
import torch.nn as nn
import torch.nn.functional as F

def gaussian_kl(mu, rho, prior_std):
    sigma = F.softplus(rho)
    prior_var = prior_std**2
    return (torch.log(prior_std / sigma) + (sigma**2 + mu**2) / (2 * prior_var) - 0.5).sum()

class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features, prior_std, bias=True):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.zeros(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -5.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.bias_rho = nn.Parameter(torch.full((out_features,), -5.0)) if bias else None
        self.prior_std = prior_std

    def forward(self, x):
        w_sigma = F.softplus(self.weight_rho)
        w = self.weight_mu + w_sigma * torch.randn_like(self.weight_mu)
        if self.bias_mu is None:
            b = None
        else:
            b_sigma = F.softplus(self.bias_rho)
            b = self.bias_mu + b_sigma * torch.randn_like(self.bias_mu)
        return F.linear(x, w, b)
    
    def kl(self):
        kl = gaussian_kl(self.weight_mu, self.weight_rho, self.prior_std)
        if self.bias_mu is not None:
            kl = kl + gaussian_kl(self.bias_mu, self.bias_rho, self.prior_std)

        return kl
    
class BayesianConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, prior_std=1.0, bias=True):
        super().__init__()
        
        w_shape = (out_channels, in_channels, kernel_size, kernel_size)

        self.weight_mu = nn.Parameter(torch.zeros(w_shape))
        self.weight_rho = nn.Parameter(torch.full(w_shape, -5.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.bias_rho = nn.Parameter(torch.full((out_channels,), -5.0)) if bias else None
        
        self.prior_std = prior_std

    def forward(self, x):
        w_sigma = F.softplus(self.weight_rho)
        w = self.weight_mu + w_sigma * torch.randn_like(self.weight_mu)
        if self.bias_mu is None:
            b = None
        else:
            b_sigma = F.softplus(self.bias_rho)
            b = self.bias_mu + b_sigma * torch.randn_like(self.bias_mu)
        return F.conv2d(x, w, b, stride=1, padding=0, dilation=1, groups=1)
    
    def kl(self):
        kl = gaussian_kl(self.weight_mu, self.weight_rho, self.prior_std)
        if self.bias_mu is not None:
            kl = kl + gaussian_kl(self.bias_mu, self.bias_rho, self.prior_std)

        return kl
    
class RegressionCNN_MFVI(nn.Module):
    def __init__(self, device, noise_covariance, prior_covariance):
        super().__init__()
        self.device = device
        self.noise_covariance = torch.tensor(noise_covariance).to(device)
        self.prior_std = prior_covariance ** 0.5

        self.conv1 = BayesianConv2d(1, 32, 4, prior_std=self.prior_std)
        self.conv2 = BayesianConv2d(32, 32, 4, prior_std=self.prior_std)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.dense1 = BayesianLinear(3_872, 128, prior_std=self.prior_std)
        self.dense2 = BayesianLinear(128, 10, prior_std=self.prior_std, bias=False)

        self.kl_beta = 0.1

    def phi(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = F.relu(self.dense1(x))
        return x

    def forward(self, x):
        x = self.phi(x)
        return self.dense2(x)    

    def kl(self):
        return self.conv1.kl() + self.conv2.kl() + self.dense1.kl() + self.dense2.kl()

    def elbo_loss(self, X, target_classes, num_train):
        targets = F.one_hot(target_classes, num_classes=10).float()
        preds = self.forward(X)
        sigma2 = self.noise_covariance

        nll = 0.5 / sigma2 * (preds - targets).pow(2).sum(dim=1).mean()
        nll = nll + 0.5 * 10 * torch.log(2 * torch.pi * sigma2)

        kl = self.kl()

        return nll + self.kl_beta * kl / num_train
    
    def fit(self, X_train, y_train):
        pass

    def predict(self, X, num_samples=50):
        was_training = self.training
        self.eval()

        preds = []
        with torch.no_grad():
            for _ in range(num_samples):
                preds.append(self.forward(X))
                
        preds = torch.stack(preds)
        mean = preds.mean(dim=0)
        epistemic = preds.var(dim=0)

        pred_var = epistemic + self.noise_covariance

        if was_training:
            self.train()

        return mean, pred_var

