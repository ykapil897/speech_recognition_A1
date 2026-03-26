# src/data/triplet_dataset.py
import random
from torch.utils.data import Dataset

class TripletDataset(Dataset):
    def __init__(self, base_dataset):
        self.base = base_dataset

        # group by speaker → video → files
        self.spk_vid_map = {}

        for s in base_dataset.samples:
            spk = s["spk"]
            vid = s["vid"]

            self.spk_vid_map.setdefault(spk, {})
            self.spk_vid_map[spk].setdefault(vid, [])
            self.spk_vid_map[spk][vid].append(s["path"])

        self.speakers = list(self.spk_vid_map.keys())

    def __len__(self):
        return len(self.speakers)

    def __getitem__(self, idx):
        spk = random.choice(self.speakers)
        vids = list(self.spk_vid_map[spk].keys())

        # choose two videos
        vid1 = random.choice(vids)
        vid2 = random.choice(vids)

        while vid2 == vid1:
            vid2 = random.choice(vids)

        # pick samples
        x1 = random.choice(self.spk_vid_map[spk][vid1])
        x2 = random.choice(self.spk_vid_map[spk][vid1])
        x3 = random.choice(self.spk_vid_map[spk][vid2])

        return x1, x2, x3, spk