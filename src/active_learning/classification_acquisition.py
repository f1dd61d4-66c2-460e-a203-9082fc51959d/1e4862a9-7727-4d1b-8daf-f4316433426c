import torch
import torch.nn.functional as F


def acq_max_entropy(X, model, num_samples):
    all_logits = model.forward_stochastic(X, num_samples)
    all_probs = F.softmax(all_logits, dim=-1)

    average_probs = torch.mean(all_probs, dim=0)
    max_entropy = -torch.sum(average_probs * torch.log(average_probs + 1e-10), dim=-1)

    return max_entropy

def acq_BALD(X, model, num_samples):
    all_logits = model.forward_stochastic(X, num_samples)
    all_probs = F.softmax(all_logits, dim=-1)

    average_probs = torch.mean(all_probs, dim=0)

    term1 = -torch.sum(average_probs * torch.log(average_probs + 1e-10), dim=-1)

    entropy_per_sample = -torch.sum(all_probs * torch.log(all_probs + 1e-10), dim=-1)
    term2 = torch.mean(entropy_per_sample, dim=0)

    return term1 - term2

def acq_mean_std(X, model, num_samples):
    all_logits = model.forward_stochastic(X, num_samples)
    all_probs = F.softmax(all_logits, dim=-1)

    std_per_class = torch.std(all_probs, dim=0)

    return torch.mean(std_per_class, dim=-1)

def acq_var_ratio(X, model, num_samples):
    all_logits = model.forward_stochastic(X, num_samples)
    all_probs = F.softmax(all_logits, dim=-1)

    average_probs = torch.mean(all_probs, dim=0)
    max_prob, _ = torch.max(average_probs, dim=-1)
    
    return 1.0 - max_prob

def acq_random(X, model, num_samples=50):
    return torch.rand(X.shape[0])