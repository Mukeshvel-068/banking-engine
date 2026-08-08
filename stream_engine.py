"""Streaming engine that reads the CSV once and yields live transactions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import pandas as pd

from config import DATASET_PATH, TARGET_TPS


@dataclass(slots=True)
class StreamCursor:
    """Tracks stream progress through the dataset."""

    rows_streamed: int = 0


class TransactionStreamer:
    """Read the dataset once and expose row-by-row live transactions."""

    def __init__(self, dataset_path=DATASET_PATH, target_tps: int = TARGET_TPS) -> None:
        self.dataset_path = dataset_path
        self.target_tps = max(1, int(target_tps))
        self._dataset: Optional[pd.DataFrame] = None
        self.cursor = StreamCursor()

    def load_dataset(self) -> pd.DataFrame:
        """Load the dataset once and cache it in memory."""

        if self._dataset is not None:
            return self._dataset

        dataset = pd.read_csv(self.dataset_path)
        if dataset.empty:
            raise ValueError("Dataset is empty.")

        self._dataset = dataset
        return dataset

    def total_transactions(self) -> int:
        """Return the total number of available transactions."""

        return len(self.load_dataset())

    def stream(self) -> Iterator[Dict[str, object]]:
        """Yield one transaction at a time at the configured rate."""

        dataset = self.load_dataset()
        interval = 1.0 / self.target_tps
        next_deadline = time.perf_counter()

        for row in dataset.itertuples(index=False):
            transaction = row._asdict()
            self.cursor.rows_streamed += 1

            now = time.perf_counter()
            if now < next_deadline:
                sleep_duration = next_deadline - now
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
                next_deadline += interval
            else:
                next_deadline = now + interval

            yield transaction
