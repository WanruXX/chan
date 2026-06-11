"""Dataset and dataloader helpers for UEIM training."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset


class SingleDataset(Dataset):
    def __init__(self, id_labels: torch.Tensor, evidence_encoder, mode_name: str):
        self.ids = id_labels[:, 0].long()
        self.labels = id_labels[:, 1].float()
        self.x = evidence_encoder.transform(self.ids, mode_name)

    def __len__(self):
        return int(self.ids.numel())

    def __getitem__(self, index):
        return self.x[index], self.labels[index]


class PairDataset(Dataset):
    def __init__(self, id_labels: torch.Tensor, encoder_prev, encoder_prev_self, encoder_curr, mode_name: str):
        prev_ids = id_labels[:, 0].long()
        curr_ids = id_labels[:, 2].long()
        self.prev_labels = id_labels[:, 1].float()
        self.curr_labels = id_labels[:, 3].float()
        self.prev_known = id_labels[:, 4].float()
        self.x_prev = encoder_prev.transform(prev_ids, mode_name)
        self.x_prev_self = encoder_prev_self.transform(prev_ids, mode_name)
        self.x_curr = encoder_curr.transform(curr_ids, mode_name)

    def __len__(self):
        return int(self.curr_labels.numel())

    def __getitem__(self, index):
        return (
            self.x_prev[index],
            self.x_prev_self[index],
            self.x_curr[index],
            self.prev_known[index],
            self.prev_labels[index],
            self.curr_labels[index],
        )


def collate_fn_single(batch):
    x, labels = zip(*batch)
    return torch.stack(x, dim=0), torch.stack(labels, dim=0)


def collate_fn_pair(batch):
    x_prev, x_prev_self, x_curr, prev_known, prev_labels, curr_labels = zip(*batch)
    return (
        torch.stack(x_prev, dim=0),
        torch.stack(x_prev_self, dim=0),
        torch.stack(x_curr, dim=0),
        torch.stack(prev_known, dim=0),
        torch.stack(prev_labels, dim=0),
        torch.stack(curr_labels, dim=0),
    )


def create_dataloader_single(id_labels, evidence_encoder, mode_name: str, batch_size: int, shuffle: bool = False):
    return DataLoader(SingleDataset(id_labels, evidence_encoder, mode_name), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn_single, num_workers=0, pin_memory=False)


def create_dataloader_pair(id_labels, encoder_prev, encoder_prev_self, encoder_curr, mode_name: str, batch_size: int, shuffle: bool = False):
    return DataLoader(PairDataset(id_labels, encoder_prev, encoder_prev_self, encoder_curr, mode_name), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn_pair, num_workers=0, pin_memory=False)
