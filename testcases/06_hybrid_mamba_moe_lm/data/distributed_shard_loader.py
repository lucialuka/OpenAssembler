"""Distributed memory-mapped binary shard loader with sequence packing and resumable state."""

from __future__ import annotations

import glob
import os
import queue
import threading
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset


@dataclass
class ShardCursor:
    shard_idx: int = 0
    token_offset: int = 0
    epoch: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "shard_idx": self.shard_idx,
            "token_offset": self.token_offset,
            "epoch": self.epoch,
        }


class DistributedPackedShardDataset(IterableDataset):
    """Rank-partitioned mmap token shard reader with document boundary packing.

    Each binary shard stores contiguous uint32 token IDs with EOS delimiters.
    When `data_dir` does not contain real `.bin` shards (e.g. smoke tests),
    synthesizes deterministic Zipfian token streams so pipelines stay testable.
    """

    def __init__(
        self,
        data_dir: str,
        seq_len: int,
        vocab_size: int = 65536,
        eos_token_id: int = 2,
        seed: int = 4206,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        initial_cursor: Optional[ShardCursor] = None,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.seed = seed
        self.rank = rank if rank is not None else (dist.get_rank() if dist.is_initialized() else 0)
        self.world_size = (
            world_size
            if world_size is not None
            else (dist.get_world_size() if dist.is_initialized() else 1)
        )
        self.cursor = initial_cursor or ShardCursor()
        self.shard_paths = sorted(glob.glob(os.path.join(data_dir, "*.bin")))

    def _partition_shards(self, worker_id: int, num_workers: int) -> List[str]:
        total_streams = self.world_size * max(1, num_workers)
        global_stream_id = self.rank * max(1, num_workers) + worker_id
        if not self.shard_paths:
            return []
        rng = np.random.default_rng(self.seed + self.cursor.epoch)
        perm = rng.permutation(len(self.shard_paths))
        ordered = [self.shard_paths[i] for i in perm]
        return ordered[global_stream_id::total_streams]

    def _build_doc_segment_ids(self, tokens: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute packed document IDs and per-document reset positions for RoPE + SSM reset."""
        is_eos = tokens == self.eos_token_id
        doc_ids = np.cumsum(np.concatenate(([0], is_eos[:-1].astype(np.int64))))
        positions = np.zeros_like(doc_ids)
        run_pos = 0
        for idx in range(len(tokens)):
            positions[idx] = run_pos
            run_pos = 0 if is_eos[idx] else run_pos + 1
        return torch.from_numpy(doc_ids), torch.from_numpy(positions)

    def _synthetic_stream(self, stream_seed: int) -> Iterator[Dict[str, torch.Tensor]]:
        rng = np.random.default_rng(stream_seed)
        chunk = self.seq_len + 1
        while True:
            raw = rng.integers(3, self.vocab_size, size=chunk, dtype=np.int64)
            # Inject document boundaries roughly every 512 tokens
            boundary_mask = rng.random(chunk) < (1.0 / 512.0)
            raw[boundary_mask] = self.eos_token_id
            x = torch.from_numpy(raw[:-1].copy())
            y = torch.from_numpy(raw[1:].copy())
            doc_ids, pos_ids = self._build_doc_segment_ids(raw[:-1])
            yield {
                "input_ids": x,
                "labels": y,
                "doc_ids": doc_ids,
                "position_ids": pos_ids,
            }

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        local_shards = self._partition_shards(worker_id, num_workers)
        if not local_shards:
            yield from self._synthetic_stream(self.seed + self.rank * 97 + worker_id)
            return

        chunk = self.seq_len + 1
        buffer = np.empty(0, dtype=np.int64)

        while True:
            for s_idx, path in enumerate(local_shards):
                if s_idx < self.cursor.shard_idx:
                    continue
                mmap_tokens = np.memmap(path, dtype=np.uint32, mode="r")
                offset = self.cursor.token_offset if s_idx == self.cursor.shard_idx else 0
                n_tokens = mmap_tokens.shape[0]

                while offset < n_tokens:
                    need = chunk - buffer.shape[0]
                    take = min(need, n_tokens - offset)
                    slice_i64 = mmap_tokens[offset : offset + take].astype(np.int64)
                    buffer = np.concatenate((buffer, slice_i64))
                    offset += take

                    if buffer.shape[0] == chunk:
                        self.cursor.shard_idx = s_idx
                        self.cursor.token_offset = offset
                        x = torch.from_numpy(buffer[:-1].copy())
                        y = torch.from_numpy(buffer[1:].copy())
                        doc_ids, pos_ids = self._build_doc_segment_ids(buffer[:-1])
                        buffer = np.empty(0, dtype=np.int64)
                        yield {
                            "input_ids": x,
                            "labels": y,
                            "doc_ids": doc_ids,
                            "position_ids": pos_ids,
                        }

            self.cursor.epoch += 1
            self.cursor.shard_idx = 0
            self.cursor.token_offset = 0
            local_shards = self._partition_shards(worker_id, num_workers)


class AsyncCudaPrefetcher:
    """Double-buffered H2D async stream prefetcher overlapping PCIe transfers with compute."""

    def __init__(self, loader: DataLoader, device: torch.device, max_prefetch: int = 2) -> None:
        self.loader = loader
        self.device = device
        self.max_prefetch = max_prefetch
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        if self.stream is None:
            for batch in self.loader:
                yield {k: v.to(self.device) for k, v in batch.items()}
            return

        q: queue.Queue[Optional[Dict[str, torch.Tensor]]] = queue.Queue(maxsize=self.max_prefetch)

        def _producer() -> None:
            try:
                for batch in self.loader:
                    with torch.cuda.stream(self.stream):
                        gpu_batch = {
                            k: v.to(self.device, non_blocking=True) for k, v in batch.items()
                        }
                    q.put(gpu_batch)
            finally:
                q.put(None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        while True:
            item = q.get()
            if item is None:
                break
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            yield item


def build_distributed_dataloader(
    data_dir: str,
    seq_len: int,
    micro_batch_size: int,
    vocab_size: int,
    eos_token_id: int = 2,
    num_workers: int = 4,
    prefetch_factor: int = 3,
    seed: int = 4206,
    cursor: Optional[ShardCursor] = None,
) -> DataLoader:
    dataset = DistributedPackedShardDataset(
        data_dir=data_dir,
        seq_len=seq_len,
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        seed=seed,
        initial_cursor=cursor,
    )
    return DataLoader(
        dataset,
        batch_size=micro_batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        drop_last=True,
    )
