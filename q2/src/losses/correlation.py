# src/losses/correlation.py
import torch

def correlation_loss(spk, env):
    spk = spk - spk.mean(dim=0)
    env = env - env.mean(dim=0)

    cov = torch.mean(spk * env)
    spk_std = torch.std(spk)
    env_std = torch.std(env)

    return torch.abs(cov / (spk_std * env_std + 1e-6))