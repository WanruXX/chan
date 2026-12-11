from collections import deque

import torch

from common.feature_def import FEAT_LIST, MacroRecent4hResult


class MacroRecent4hFeature:
    def __init__(self):
        self.columns = [feature.value for feature in FEAT_LIST["macro_recent_4h"]]
        self.history = deque()

    def update(self, timestamp, row, is_top, is_t1):
        timestamp = int(timestamp)
        while self.history and self.history[-1][0] >= timestamp:
            self.history.pop()
        while self.history and self.history[0][0] < timestamp - 4 * 60 * 60:
            self.history.popleft()
        if not is_t1:
            return None

        current = row[self.columns].to(torch.float64)
        means = []
        counts = []
        for side in (is_top, not is_top):
            values = [values for _, top, values in self.history if top == side]
            counts.append(len(values))
            means.append(torch.stack(values).mean(dim=0) if values else current)
        count = torch.tensor(counts, dtype=torch.float32).reshape(1, 1, 2)
        result = MacroRecent4hResult(
            values=torch.stack(means, dim=-1).float().unsqueeze(0),
            counts=count,
            feature_mask=count.bool().expand(1, len(self.columns), 2).contiguous(),
        )
        self.history.append((timestamp, bool(is_top), current.clone()))
        return result