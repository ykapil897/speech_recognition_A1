# src/losses/env_loss.py
import torch
import torch.nn.functional as F

def env_triplet_loss(env1, env2, env3, margin=1.0):
    pos = F.pairwise_distance(env1, env2)
    neg = F.pairwise_distance(env1, env3)
    return torch.mean(torch.clamp(margin + pos - neg, min=0))