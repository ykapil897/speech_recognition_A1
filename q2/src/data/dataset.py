# src/data/dataset.py

import os
from torch.utils.data import Dataset

class VoxCelebDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        self.spk_to_idx = {}

        for spk_id in os.listdir(root_dir):
            spk_path = os.path.join(root_dir, spk_id)
            if not os.path.isdir(spk_path):
                continue

            if spk_id not in self.spk_to_idx:
                self.spk_to_idx[spk_id] = len(self.spk_to_idx)

            for video in os.listdir(spk_path):
                video_path = os.path.join(spk_path, video)
                if not os.path.isdir(video_path):
                    continue

                for file in os.listdir(video_path):
                    if file.endswith(".wav"):
                        self.samples.append({
                            "path": os.path.join(video_path, file),
                            "spk": self.spk_to_idx[spk_id],
                            "vid": video
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]