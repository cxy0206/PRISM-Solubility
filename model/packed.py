"""Packed, immutable molecular inputs and differentiable PRISM message passing."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F

from model.graph_features import ATOM, BOND, SHARD_SIZE, make_arrays


@dataclass
class PackedBatch:
    x: torch.Tensor
    bond_sum: torch.Tensor
    neighbors: torch.Tensor
    groups: torch.Tensor
    counts: torch.Tensor
    global_features: Optional[torch.Tensor] = None
    prior: Optional[torch.Tensor] = None
    y: Optional[torch.Tensor] = None
    endpoints: Optional[torch.Tensor] = None
    edge_attr: Optional[torch.Tensor] = None

    def __len__(self):
        return len(self.counts)

    def to(self, device):
        return PackedBatch(**{
            name: value.to(device, non_blocking=True) if value is not None else None
            for name, value in vars(self).items()
        })


def _open(source):
    if isinstance(source, Path):
        return np.load(source, allow_pickle=False)
    return nullcontext(source)


def _offsets(counts):
    return counts.cumsum() - counts


def _rows(ids, counts, offsets):
    sizes = counts[ids]
    starts = _offsets(sizes)
    groups = np.repeat(np.arange(len(ids)), sizes)
    rows = np.arange(len(groups)) + (offsets[ids] - starts)[groups]
    return rows, groups, starts


class GraphStore:
    """Load one shard at a time, retaining only the requested prior in memory."""

    def __init__(self, sources, device, *, prior="off", globals_on=False,
                 bonds=False, storage="auto"):
        if prior not in ("off", 0, 1, 2, None):
            raise ValueError(f"Unknown prior index: {prior}")
        self.smiles = []
        counts, edge_counts, valid = [], [], []
        width = 1
        for source in sources:
            with _open(source) as a:
                names = a["smiles"].tolist()
                if not names:
                    continue
                valid.append(source)
                self.smiles.extend(names)
                counts.append(a["counts"])
                width = max(width, a["neighbors"].shape[1])
                if bonds:
                    edge_counts.append(a["edge_counts"])
        if not counts:
            raise ValueError("No valid graphs remain after filtering.")
        self.counts = np.concatenate(counts)
        self.offsets = _offsets(self.counts)
        n = int(self.counts.sum())
        self.bonds = bonds
        specs = dict(x=(n, len(ATOM), torch.float32), bond_sum=(n, len(BOND), torch.float32),
                     neighbors=(n, width, torch.int32))
        if bonds:
            self.edge_counts = np.concatenate(edge_counts)
            self.edge_offsets = _offsets(self.edge_counts)
            e = int(self.edge_counts.sum())
            specs.update(endpoints=(e, 2, torch.int32), edge_attr=(e, len(BOND), torch.uint8))
        if globals_on:
            specs["global_features"] = (len(self), 8, torch.float32)
        if prior != "off":
            if prior is None:
                specs["prior"] = (len(self), 2048, torch.uint8)
            else:
                specs["prior"] = (len(self), (10, 10, 14)[prior], torch.float32)

        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        footprint = sum(r * c * torch.empty((), dtype=d).element_size()
                        for r, c, d in specs.values())
        if storage == "cpu" or (self.device.type == "cuda" and storage == "auto"
                                and footprint + (2 << 30) > torch.cuda.mem_get_info(self.device)[0]):
            self.device = torch.device("cpu")
        print(f"[graphs] {len(self):,} molecules, {n:,} atoms, {footprint / 2**20:.1f} MiB on {self.device}")
        self.arrays = {k: torch.empty((r, c), device=self.device, dtype=d)
                       for k, (r, c, d) in specs.items()}
        pos = dict.fromkeys(specs, 0)
        for source in valid:
            with _open(source) as a:
                for name, target in self.arrays.items():
                    if name != "prior":
                        block = a[name]
                    elif prior is None:
                        block = np.unpackbits(a["fp"], axis=1)
                    else:
                        block = a["vsa"][:, (slice(0, 10), slice(10, 20), slice(20, 34))[prior]]
                    start = pos[name]
                    dest = target[start:start + len(block)]
                    if name == "neighbors" and block.shape[1] < width:
                        dest.fill_(-1)
                        dest = dest[:, :block.shape[1]]
                    if tuple(dest.shape) != block.shape:
                        raise ValueError(f"Unexpected shape for {name}: {block.shape}")
                    dest.copy_(torch.from_numpy(block))
                    pos[name] += len(block)
        if any(pos[k] != len(v) for k, v in self.arrays.items()):
            raise ValueError("Inconsistent feature cache lengths.")

    def __len__(self):
        return len(self.smiles)

    def batch(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        rows, group, starts = _rows(ids, self.counts, self.offsets)
        def index(a):
            return torch.as_tensor(a, device=self.device, dtype=torch.long)
        r, groups, off = index(np.stack((rows, group, starts[group]))).unbind()
        nb = self.arrays["neighbors"].index_select(0, r)
        # Index 0 represents the constant zero message; real indices start at 1.
        nb = (nb + off[:, None] + 1).masked_fill(nb < 0, 0)
        mols = index(ids)
        extra = {k: self.arrays[k].index_select(0, mols)
                 for k in ("global_features", "prior") if k in self.arrays}
        if self.bonds:
            edges, owners, _ = _rows(ids, self.edge_counts, self.edge_offsets)
            e, shift = index(np.stack((edges, starts[owners]))).unbind()
            extra["endpoints"] = self.arrays["endpoints"].index_select(0, e) + shift[:, None]
            extra["edge_attr"] = self.arrays["edge_attr"].index_select(0, e).float()
        return PackedBatch(self.arrays["x"].index_select(0, r),
                           self.arrays["bond_sum"].index_select(0, r),
                           nb, groups, index(self.counts[ids])[:, None], **extra)


@dataclass
class GraphRow:
    store: GraphStore
    idx: int
    y: Optional[float] = None

    @property
    def smiles(self):
        return self.store.smiles[self.idx]

    @property
    def x(self):
        start = self.store.offsets[self.idx]
        return self.store.arrays["x"][start:start + self.store.counts[self.idx]]

    @property
    def edge_attr(self):
        # Checkpoint loading needs only the feature width.
        start = self.store.edge_offsets[self.idx]
        return self.store.arrays["edge_attr"][start:start + self.store.edge_counts[self.idx]]


def graph_rows(smiles, device, labels=None, *, globals_on=False):
    """Share repeated molecules without merging observations, temperatures or targets."""
    unique = list(dict.fromkeys(smiles))
    parts = [make_arrays(unique[i:i + SHARD_SIZE], pretrain=False, globals_on=globals_on, bonds=True)
             for i in range(0, len(unique), SHARD_SIZE)]
    store = GraphStore(parts, device, globals_on=globals_on, bonds=True)
    lookup = {s: i for i, s in enumerate(unique)}
    return [GraphRow(store, lookup[s], None if labels is None else float(labels[i]))
            for i, s in enumerate(smiles)]


def collate_graphs(rows):
    if not isinstance(rows[0], GraphRow):
        from torch_geometric.data import Batch
        return Batch.from_data_list(list(rows))
    store = rows[0].store
    if any(r.store is not store for r in rows):
        raise ValueError("Cannot combine indices from different graph stores.")
    batch = store.batch([r.idx for r in rows])
    if rows[0].y is not None:
        batch.y = torch.tensor([r.y for r in rows], device=store.device, dtype=torch.float32)
    return batch


def _gather_sum(messages, neighbors):
    k, n, h = messages.shape
    padded = F.pad(messages, (0, 0, 1, 0))
    gathered = padded.index_select(1, neighbors.flatten())
    return gathered.reshape(k, n, neighbors.shape[1], h).sum(2)


class NeighborSum(torch.autograd.Function):
    """For symmetric molecular adjacency A, the adjoint is A itself.

    Gathering again avoids atomic additions to the shared padding slot. The
    graph builder inserts both orientations of every bond, including duplicates.
    """
    @staticmethod
    def forward(ctx, messages, neighbors):
        ctx.save_for_backward(neighbors)
        return _gather_sum(messages, neighbors)

    @staticmethod
    def backward(ctx, grad):
        return _gather_sum(grad, ctx.saved_tensors[0]), None


def _bond_pass(batch, net):
    if batch.endpoints is None:
        raise ValueError("Bond messages require a store with bonds=True.")
    src = batch.endpoints.flatten()
    dst = batch.endpoints.flip(1).flatten()
    initial = net.W_i(batch.edge_attr.repeat_interleave(2, dim=0))
    msg = net.act_func(initial)
    for step in range(net.depth):
        agg = msg.new_zeros((len(batch.x), net.hidden_size)).index_add_(0, dst, msg)
        if step < net.depth - 1:
            rev = msg.reshape(-1, 2, net.hidden_size).flip(1).reshape_as(msg)
            update = agg.index_select(0, src) - rev
            msg = net.dropout_layer(net.act_func(initial + net.W_h(update)))
    return net.dropout_layer(net.act_func(net.W_o(torch.cat((batch.x, agg.float()), 1))))


def _atom_pass(batch, nets):
    """Fuse compatible branches with batched GEMMs, keeping all parameters independent."""
    def weights(attr):
        layers = [getattr(m, attr) for m in nets]
        return (torch.stack([l.bias for l in layers])[:, None, :],
                torch.stack([l.weight for l in layers]).transpose(1, 2))

    def linear(tensor, params):
        return torch.baddbmm(params[0], tensor, params[1])

    x = batch.x.expand(len(nets), -1, -1)
    initial = linear(x, weights("W_i"))
    msg = initial.relu()
    bonds = batch.bond_sum.to(msg.dtype).expand(len(nets), -1, -1)
    wh = weights("W_h")
    drop = nets[0].dropout_layer
    for _ in range(nets[0].depth - 1):
        agg = NeighborSum.apply(msg, batch.neighbors)
        msg = drop((initial + linear(torch.cat((agg, bonds), 2), wh)).relu())
    output = NeighborSum.apply(msg, batch.neighbors)
    return drop(linear(torch.cat((x, output.float()), 2), weights("W_o")).relu())


def use_bf16(device):
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()


def encode_many(encoders, batch, *, amp=True):
    """Return [molecules, priors, hidden]. Use FP32 for pooling and prediction heads."""
    if not isinstance(batch, PackedBatch):
        return torch.stack([m(batch) for m in encoders], dim=1)
    device = encoders[0].device
    if batch.x.device != device:
        batch = batch.to(device)
    nets = [m.mpn.encoder for m in encoders]
    signatures = {(m.depth, m.hidden_size, m.dropout_layer.p, m.training) for m in nets}
    if len(nets) > 1 and (len(signatures) != 1 or not all(m.atom_messages for m in nets)):
        return torch.cat([encode_many([m], batch, amp=amp) for m in encoders], dim=1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=amp and use_bf16(device)):
        if nets[0].atom_messages:
            atom = _atom_pass(batch, nets)
        else:
            atom = _bond_pass(batch, nets[0]).unsqueeze(0)
    pool = atom.new_zeros((len(nets), len(batch), atom.size(-1)), dtype=torch.float32)
    out = (pool.index_add_(1, batch.groups, atom.float()) / batch.counts).transpose(0, 1)
    if any(m.global_encoder is not None for m in encoders):
        if batch.global_features is None:
            raise ValueError("Missing global input features.")
        out = torch.stack([torch.cat((out[:, i], m.global_encoder(batch.global_features)), 1)
                           if m.global_encoder is not None else out[:, i]
                           for i, m in enumerate(encoders)], 1)
    return out
