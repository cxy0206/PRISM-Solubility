#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRISM prior-specific relational pretraining.

Train one encoder per VSA or fingerprint prior. Global molecular features are
optional and disabled by default. Checkpoints contain the encoder configuration.
"""

import os
import random
import json
import csv
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

from torch.utils.data import DataLoader, random_split

from model.graph_features import ATOM, BOND, prepare_shards
from model.packed import GraphStore, use_bf16
from model.mpn_vas_st import GNNModelWithNewLoss


def load_corpus(args, prior):
    frame = pd.read_csv(args.data_csv)
    col = next((c for c in ("smiles", "SMILES") if c in frame), None)
    if col is None:
        raise ValueError("Expected a smiles or SMILES column.")
    bonds = args.message_type == "bond"
    shards = prepare_shards(frame[col].tolist(), args.cache_dir, globals_on=args.use_global_features,
                            bonds=bonds, workers=args.workers)
    store = GraphStore(shards, args.device, prior=prior, globals_on=args.use_global_features,
                       bonds=bonds, storage=args.cache_device)
    print(f"[data] read {len(frame)} rows, filtered {len(frame) - len(store)}")
    return store


def train_packed(
    model,
    store,
    save_path: str,
    num_epochs: int = 100,
    lr: float = 5e-5,
    weight_decay: float = 1e-4,
    patience: int = 50,
    batch_size: int = 512,
    best_val_loss_all: float = float("inf"),
    exp_name: Optional[str] = None,
    seed: int = 42,
) -> float:
    """Train one prior using a seeded split of valid input rows."""
    if batch_size < 2 or num_epochs < 1:
        raise ValueError("Use batch_size >= 2 and num_epochs >= 1.")
    print(f"[train] Saving artifacts to: {save_path}")
    os.makedirs(save_path, exist_ok=True)

    model.batch_size = batch_size
    config = {
        "exp_name": exp_name or "",
        "seed": seed,
        "encoder_config": model.encoder_config(),
        "precision": "bf16" if getattr(model, "amp", True) and use_bf16(model.device) else "fp32",
        "graph_device": str(store.device),
        "valid_rows": len(store),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_epochs": num_epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "batch_size": batch_size,
        "tau": float(getattr(model, "tau", 0.1)),
        "tau_phys": model.tau_physical,
        "tau_phys_scale": float(getattr(model, "tau_phys_scale", 0.5)),
        "property_index": getattr(model, "property_index", None),
        "hidden_dim": getattr(model, "hidden_dim", None),
        "dropout_rate": getattr(model, "dropout_rate", None),
        "cov_num": getattr(model, "cov_num", None),
    }
    with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # Dataset & loaders
    ds = range(len(store))
    n_train = int(0.8 * len(ds))
    if n_train < 2 or len(ds) - n_train < 2:
        raise ValueError("Pretraining needs at least two graphs in both train and validation sets.")
    train_set, val_set = random_split(
        ds, [n_train, len(ds) - n_train], generator=torch.Generator().manual_seed(seed)
    )
    split_rows = [(i, "train") for i in train_set.indices] + [(i, "val") for i in val_set.indices]
    pd.DataFrame([
        {"graph_index": i, "smiles": store.smiles[i], "split": split} for i, split in split_rows
    ]).sort_values("graph_index").to_csv(os.path.join(save_path, "split.csv"), index=False)

    # DataLoader shuffles only integer IDs. A final singleton has no possible
    # neighbor, so include it in the preceding batch rather than discard a row.
    def batches(subset, shuffle):
        loader = DataLoader(subset, batch_size=batch_size, shuffle=shuffle, collate_fn=list)
        iterator = iter(loader)
        for i, ids in enumerate(iterator):
            if len(subset) % batch_size == 1 and i == len(loader) - 2:
                ids.extend(next(iterator))
            yield store.batch(ids).to(model.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay,
                                 fused=model.device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(patience // 2, 1)
    )

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []

    # CSV logs
    hist_csv = os.path.join(save_path, "history.csv")
    tau_csv = os.path.join(save_path, "tau_phys_epoch.csv")
    with open(hist_csv, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])
    with open(tau_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "tau_phys_mean", "tau_phys_median",
             "tau_phys_min", "tau_phys_max", "tau_phys_count"]
        )

    for epoch in tqdm(range(1, num_epochs + 1), desc="Training"):
        temperatures = []

        started = time.perf_counter()
        model.train()
        losses = []
        for batch in batches(train_set, True):
            optimizer.zero_grad(set_to_none=True)
            loss = model.get_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.detach())
            temperatures.append(model.last_teacher_tau)
        avg_train_loss = torch.stack(losses).mean().item()
        if not np.isfinite(avg_train_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        train_losses.append(avg_train_loss)

        model.eval()
        with torch.no_grad():
            validation = []
            for batch in batches(val_set, False):
                validation.append(model.get_loss(batch))
                temperatures.append(model.last_teacher_tau)
        avg_val_loss = torch.stack(validation).mean().item()
        if not np.isfinite(avg_val_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        # Read statistics back once per epoch.
        tau = torch.stack(temperatures).float().cpu()
        with open(hist_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoch, avg_train_loss, avg_val_loss, lr_now])
        with open(tau_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoch, tau.mean().item(), tau.median().item(),
                                    tau.min().item(), tau.max().item(), len(tau)])
        print(
            f"Epoch {epoch}/{num_epochs} ({len(losses)} steps, {time.perf_counter()-started:.2f}s) | "
            f"Train {avg_train_loss:.4f} | Val {avg_val_loss:.4f} | "
            f"LR {lr_now:.2e} | tau_phys(mean) {tau.mean().item():.4g}"
        )

        # --------- early stopping & best model saving ---------
        if avg_val_loss < best_val_loss and avg_val_loss < best_val_loss_all:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(
                {
                    "format_version": 2,
                    "encoder_config": model.encoder_config(),
                    "encoder_state_dict": model.state_dict(),
                    "config": config,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                os.path.join(save_path, "best_model.pth"),
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[train] Early stopping at epoch {epoch}")
                break

    # --------- plot training curve with baseline log N ---------
    def avg_logN(subset):
        full, tail = divmod(len(subset), batch_size)
        n_batches = full + int(tail > 1)
        return float(np.log(len(subset) / n_batches - 1))

    baseline_train = avg_logN(train_set)
    baseline_val = avg_logN(val_set)

    if val_losses:
        plt.figure(figsize=(10, 5))
        epochs = range(1, len(train_losses) + 1)
        plt.plot(epochs, train_losses, label="Train Loss")
        plt.plot(epochs, val_losses, label="Val Loss")
        plt.axhline(
            y=baseline_train,
            linestyle="--",
            linewidth=1.5,
            label=f"Train Baseline (log N)≈{baseline_train:.3f}",
        )
        plt.axhline(
            y=baseline_val,
            linestyle=":",
            linewidth=1.5,
            label=f"Val Baseline (log N)≈{baseline_val:.3f}",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training Process (Best Val Loss: {best_val_loss:.4f})")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_path, "training_curve.png"))
        plt.close()

    return best_val_loss


# =============================================================================
# Main entry point
# =============================================================================

def build_model(
    atom_dim: int,
    bond_dim: int,
    num_global_features: int,
    property_index: Optional[int],
    hidden_dim: int,
    cov_num: int,
    dropout_rate: float,
    tau: float,
    tau_phys_scale: float,
    save_path: str,
    atom_messages: bool = True,
):
    """Build one independent prior encoder."""
    return GNNModelWithNewLoss(
        num_node_features=atom_dim,
        num_edge_features=bond_dim,
        num_global_features=num_global_features,
        hidden_dim=hidden_dim,
        cov_num=cov_num,
        dropout_rate=dropout_rate,
        property_index=property_index,  # 0, 1, 2, or None
        atom_messages=atom_messages,
        tau=tau,
        tau_phys_scale=tau_phys_scale,
    )


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the pretraining script.
    """
    parser = argparse.ArgumentParser(
        description="Single-run pretraining script for PRISM-style GNN encoder."
    )
    parser.add_argument(
        "--data_csv",
        type=str,
        default="data/zinc15_250K.csv",
        help="Path to the input CSV file (must contain 'smiles' column).",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="mpnn_pretrain",
        help="Directory to store all artifacts of this run.",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size (number of graphs per batch).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay for Adam optimizer.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stopping patience (in epochs).",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help="Hidden dimension of the GNN encoder.",
    )
    parser.add_argument(
        "--cov_num",
        type=int,
        default=3,
        help="Number of covariance channels / message-passing steps (project-specific).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate in the GNN encoder.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.1,
        help="Logits temperature hyperparameter used in the contrastive loss.",
    )
    parser.add_argument(
        "--tau_phys_scale",
        type=float,
        default=0.5,
        help="Scaling factor for the physical temperature (tau_phys).",
    )
    parser.add_argument(
        "--property_index",
        type=str,
        default="0",
        help=(
            "Which VSA channel to treat as supervised property index. "
            "Options: '0', '1', '2', or 'none'."
        ),
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="",
        help="Optional experiment name stored in config.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_global_features", action="store_true", help="Opt in to global descriptor inputs; disabled by default.")
    parser.add_argument("--message_type", choices=["atom", "bond"], default="atom")
    parser.add_argument("--cache_dir", default=".prism_cache")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="CPU processes for uncached RDKit feature preparation.")
    parser.add_argument("--cache_device", choices=("auto", "cpu", "device"), default="auto",
                        help="Where to keep packed inputs. auto reserves 2 GiB for CUDA training.")
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto",
                        help="Use BF16 on supported CUDA devices or force FP32.")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Map the prior name to the VSA index or the fingerprint path.
    if args.property_index.lower() in ["none", "-1"]:
        property_index = None
    else:
        property_index = int(args.property_index)

    if property_index not in (0, 1, 2, None):
        raise ValueError("Choose a property index of 0, 1, 2 or none.")
    store = load_corpus(args, property_index)
    atom_dim, bond_dim = len(ATOM), len(BOND)
    num_global_features = 8 if args.use_global_features else 0

    print(f"[info] atom_dim={atom_dim}, bond_dim={bond_dim}, "
          f"num_global_features={num_global_features}")

    # Initialize one prior-specific encoder.
    model = build_model(
        atom_dim=atom_dim,
        bond_dim=bond_dim,
        num_global_features=num_global_features,
        property_index=property_index,
        hidden_dim=args.hidden_dim,
        cov_num=args.cov_num,
        dropout_rate=args.dropout,
        tau=args.tau,
        tau_phys_scale=args.tau_phys_scale,
        save_path=args.save_dir,
        atom_messages=args.message_type == "atom",
    ).to(torch.device(args.device))

    model.amp = args.precision == "auto"
    train_kwargs = dict(
        num_epochs=args.num_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        batch_size=args.batch_size,
        best_val_loss_all=float("inf"),  # single run
        exp_name=args.exp_name,
        seed=args.seed,
    )

    best_val_loss = train_packed(
        model=model,
        store=store,
        save_path=args.save_dir,
        **train_kwargs,
    )

    print(f"[done] Training finished. Best validation loss: {best_val_loss:.6f}")
    print(f"[done] All artifacts saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
