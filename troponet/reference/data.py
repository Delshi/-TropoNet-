"""Checksummed CIFAR training-only data and independent resumable streams."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

MD5 = "c32a1d4ab5d03f1284b67883e8d87530"


def load(root, validation_size=5000, split_seed=1729):
    archive = Path(root) / "cifar-10-binary.tar.gz"
    if not archive.is_file():
        raise FileNotFoundError(f"CIFAR-10 binary archive required: {archive}")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5:
        raise ValueError("CIFAR-10 archive checksum mismatch")
    if validation_size <= 0 or validation_size % 10:
        raise ValueError("Validation size must be positive and divisible by ten")
    records = []
    with tarfile.open(archive, "r:gz") as source:
        # No test member is opened; validation comes only from official train.
        for i in range(1, 6):
            member = source.getmember(f"cifar-10-batches-bin/data_batch_{i}.bin")
            if not member.isfile() or member.size != 10000 * 3073:
                raise ValueError("Invalid CIFAR training member")
            with source.extractfile(member) as stream:
                records.append(np.frombuffer(stream.read(), np.uint8).reshape(10000, 3073))
    array = np.concatenate(records)
    del records
    labels = array[:, 0].astype(np.int64)
    rng = np.random.default_rng(split_seed)
    train, validation = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        quota = validation_size // 10
        if quota >= len(indices):
            raise ValueError("Not enough training examples per class")
        validation.extend(indices[:quota])
        train.extend(indices[quota:])
    train, validation = np.sort(train), np.sort(validation)
    ids = {"train": train, "validation": validation}
    result = {
        name: (torch.from_numpy(array[ix, 1:].copy().reshape(-1, 3, 32, 32)),
               torch.from_numpy(labels[ix].copy()))
        for name, ix in ids.items()
    }
    result["metadata"] = {
        "archive_md5": MD5, "split_seed": split_seed,
        "split_sha256": hashlib.sha256(train.astype("<i8").tobytes() + validation.astype("<i8").tobytes()).hexdigest(),
        "train_count": len(train), "validation_count": len(validation),
        "test_used": False, "input_range": [0., 1.],
        "augmentation": "reflect_pad4_crop32_flip",
    }
    return result


def batch(data, split, ids, device, augmentation=None):
    images, labels = data[split]
    x = images[ids].to(device=device, dtype=torch.float32)
    if images.dtype == torch.uint8:
        x = x / 255.
    y = labels[ids].to(device=device, dtype=torch.long)
    if augmentation is not None:
        if tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("CIFAR augmentation requires 3x32x32 tensors")
        offsets = torch.randint(9, (len(x), 2), generator=augmentation).to(device)
        flip = (torch.rand(len(x), generator=augmentation) < .5).to(device)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        rows = offsets[:, 0, None, None] + torch.arange(32, device=device)[None, :, None]
        columns = offsets[:, 1, None, None] + torch.arange(32, device=device)[None, None, :]
        x = padded[torch.arange(len(x), device=device)[:, None, None], :, rows, columns].permute(0, 3, 1, 2)
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return x.contiguous(), y


class Streams:
    """Probe number cannot change ordinary sample order or augmentation RNG.

    The constructor's v024 default preserves standalone callers. The v025
    production config explicitly selects legacy_v022 for ordinary shuffle and
    augmentation; proposal/confirmation streams retain their v024 seeds.
    """
    NAMES = ("shuffle", "ordinary_aug", "P_ids", "P_aug", "C_ids", "C_aug")

    def __init__(self, count: int, seed: int, scheme: str = 'v024'):
        if count < 1:
            raise ValueError("Empty training partition")
        self.count = int(count)
        if scheme not in ('v024', 'legacy_v022'):
            raise ValueError('Unknown ordinary data stream scheme')
        self.scheme = scheme
        for i, name in enumerate(self.NAMES):
            offset = 101 + i if scheme == 'legacy_v022' and i < 2 else 1001 + i
            setattr(self, name, torch.Generator().manual_seed(seed + offset))
        self.order = torch.empty(0, dtype=torch.long)
        self.position = self.epoch = 0

    def train(self, size: int):
        if not 0 < size <= self.count:
            raise ValueError("Ordinary batch must fit the training partition")
        if self.position + size > len(self.order):
            self.order = torch.randperm(self.count, generator=self.shuffle)
            self.position = 0
            self.epoch += 1
        result = self.order[self.position:self.position + size]
        self.position += size
        return result

    def panel(self, name: str, data, count: int, size: int, device):
        if name not in ("P", "C") or count < 1 or size < 1:
            raise ValueError("Invalid probe panel")
        result = []
        for _ in range(count):
            indices = torch.randint(self.count, (size,), generator=getattr(self, name + "_ids"))
            result.append(batch(data, "train", indices, device, getattr(self, name + "_aug")))
        return result

    def state_dict(self):
        return {"count": self.count, "scheme": self.scheme, "position": self.position, "epoch": self.epoch,
                "order": self.order.clone(),
                **{name: getattr(self, name).get_state() for name in self.NAMES}}

    def load_state_dict(self, state):
        if state.get('scheme', 'v024') != self.scheme:
            raise ValueError('Ordinary data stream scheme changed during resume')
        if int(state["count"]) != self.count:
            raise ValueError("Training partition changed during resume")
        order = state["order"].cpu()
        if len(order) not in (0, self.count) or not 0 <= state["position"] <= len(order):
            raise ValueError("Invalid ordinary stream checkpoint")
        if len(order) and (order.dtype != torch.long or not torch.equal(order.sort().values, torch.arange(self.count))):
            raise ValueError("Invalid ordinary stream permutation")
        self.order = order.clone()
        self.position, self.epoch = int(state["position"]), int(state["epoch"])
        for name in self.NAMES:
            getattr(self, name).set_state(state[name].cpu())
