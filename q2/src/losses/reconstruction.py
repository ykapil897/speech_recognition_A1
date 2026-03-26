# src/losses/reconstruction.py
import torch.nn.functional as F

def reconstruction_loss(x, recon):
    return F.l1_loss(recon, x)