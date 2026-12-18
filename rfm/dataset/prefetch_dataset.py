import multiprocessing as mp
import os
import torch
from torch.utils.data import IterableDataset, get_worker_info
from torch.utils.data._utils.collate import default_collate

import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)


def build_dataset(cfg_dataset):

    dataset_kwargs = OmegaConf.to_container(cfg_dataset.dataset_kwargs, resolve=True)

    dataset = hydra.utils.instantiate(cfg_dataset.dataset_actor, **dataset_kwargs)

    if cfg_dataset.get("use_prefetch", True):
        # Offset by distributed rank so each GPU's producers generate a
        # different sample stream instead of near-identical ones.
        rank = int(os.environ.get("RANK", "0"))
        return PrefetchProcessedDataset(
            dataset=dataset,
            prefetch_size=cfg_dataset.prefetch_size,
            num_producers=cfg_dataset.num_producers,
            shuffle=True,
            seed=cfg_dataset.get("seed", 42) + rank * 10_000,
        )

    return dataset


def _default_move_to_shared(sample):
    if isinstance(sample, torch.Tensor):
        sample = sample.contiguous()
        if not sample.is_shared():
            sample = sample.share_memory_()
        return sample
    elif isinstance(sample, dict):
        return {k: _default_move_to_shared(v) for k, v in sample.items()}
    elif isinstance(sample, (list, tuple)):
        return type(sample)(_default_move_to_shared(v) for v in sample)
    return sample


def _producer_loop(
    dataset,
    out_queue,
    stop_event,
    worker_id,
    num_workers,
    shuffle,
    seed,
):

    try:
        n = len(dataset)

        rng = torch.Generator()
        rng.manual_seed(seed + worker_id)

        while not stop_event.is_set():
            if shuffle:
                indices = torch.randperm(n, generator=rng).tolist()
            else:
                indices = list(range(n))

            indices = indices[worker_id::num_workers]

            for idx in indices:
                if stop_event.is_set():
                    break

                sample = dataset[idx]

                sample = _default_move_to_shared(sample)

                out_queue.put(sample)

    except Exception as e:
        try:
            out_queue.put(("__EXCEPTION__", repr(e)))
        except Exception:
            pass


class PrefetchProcessedDataset(IterableDataset):
    def __init__(
        self,
        dataset,
        prefetch_size=128,
        num_producers=4,
        shuffle=True,
        seed=42,
        **kwargs,
    ):
        super().__init__()

        self.dataset = dataset
        self.prefetch_size = prefetch_size
        self.num_producers = num_producers
        self.shuffle = shuffle
        self.seed = seed

        self._queue = None
        self._stop_event = None
        self._procs = []
        self._started = False

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def _start(self):

        if self._started:
            return

        ctx = mp.get_context("spawn")

        self._queue = ctx.Queue(maxsize=self.prefetch_size)
        self._stop_event = ctx.Event()
        self._procs = []

        for worker_id in range(self.num_producers):
            p = ctx.Process(
                target=_producer_loop,
                args=(
                    self.dataset,
                    self._queue,
                    self._stop_event,
                    worker_id,
                    self.num_producers,
                    self.shuffle,
                    self.seed,
                ),
                daemon=True,
            )
            p.start()
            self._procs.append(p)

        self._started = True

    def _shutdown(self):

        if not self._started:
            return

        if self._stop_event is not None:
            self._stop_event.set()

        for p in self._procs:
            if p.is_alive():
                p.join(timeout=1.0)

            if p.is_alive():
                p.terminate()

        self._procs = []
        self._queue = None
        self._stop_event = None
        self._started = False

    def __iter__(self):

        worker_info = get_worker_info()

        if worker_info is not None:
            raise RuntimeError(
                "Use DataLoader(..., num_workers=0). PrefetchProcessedDataset already uses multiprocessing."
            )

        self._start()

        for _ in range(len(self)):
            item = self._queue.get()

            if isinstance(item, tuple) and item[0] == "__EXCEPTION__":
                raise RuntimeError(f"Producer failed: {item[1]}")

            yield item

    def __del__(self):
        try:
            self._shutdown()
        except Exception:
            pass


def nested_collate(batch):
    return default_collate(batch)
