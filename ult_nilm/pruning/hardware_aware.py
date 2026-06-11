from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from ult_nilm.networks.elastic import NILMSupernet
from ult_nilm.pruning.lookup_table import MemoryLookupTable


@dataclass
class PruneResult:
    config: dict
    memory_bytes: int
    val_loss: float
    penalised_loss: float


def _evaluate_config(
    supernet: NILMSupernet,
    config: dict,
    val_loader: DataLoader,
    device: torch.device,
    loss_fn,
    max_batches: int | None,
) -> float:
    supernet.set_active_subnet(ks=config["ks"], e=config["e"], d=config["d"])
    supernet.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(val_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            pred = supernet(x)
            if supernet.seq2seq and y.dim() == pred.dim() - 1:
                y = y.unsqueeze(-1)
            total += loss_fn(pred, y).item()
            n += 1
    return total / max(1, n)


def _penalise(val_loss: float, memory_bytes: int, memory_budget: int, rho: float) -> float:
    overflow = max(0, memory_bytes - memory_budget)
    return val_loss + rho * overflow


def _mutate(config: dict, supernet: NILMSupernet, mutation_rate: float = 0.25) -> dict:
    new_config = {k: list(v) for k, v in config.items()}
    for i in range(len(new_config["ks"])):
        if random.random() < mutation_rate:
            new_config["ks"][i] = random.choice(supernet.ks_list)
        if random.random() < mutation_rate:
            new_config["e"][i] = random.choice(supernet.expand_ratio_list)
    for i in range(len(new_config["d"])):
        if random.random() < mutation_rate:
            new_config["d"][i] = random.choice(supernet.depth_list)
    return new_config


def prune_subnet(
    supernet: NILMSupernet,
    lookup_table: MemoryLookupTable,
    val_loader: DataLoader,
    memory_budget: int,
    rho: float = 1e6,
    method: str = "sample",
    num_samples: int = 256,
    num_generations: int = 10,
    max_batches_per_eval: int | None = 4,
    loss_fn=None,
    seed: int | None = None,
) -> PruneResult:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    device = next(supernet.parameters()).device
    loss_fn = loss_fn if loss_fn is not None else torch.nn.MSELoss()
    original_depth = list(supernet.runtime_depth)

    def _score(config: dict) -> tuple[float, int, float]:
                                                                         
        memory = lookup_table.lookup_from_sample(config, reduction="param")
        val_loss = _evaluate_config(
            supernet, config, val_loader, device, loss_fn, max_batches_per_eval
        )
        return _penalise(val_loss, memory, memory_budget, rho), memory, val_loss

    best: PruneResult | None = None
    candidates: list[dict] = [supernet.sample_active_subnet() for _ in range(num_samples)]
    for config in candidates:
        penalised, memory, val_loss = _score(config)
        if best is None or penalised < best.penalised_loss:
            best = PruneResult(
                config=copy.deepcopy(config),
                memory_bytes=memory,
                val_loss=val_loss,
                penalised_loss=penalised,
            )

    if method == "evolution" and best is not None:
        for _ in range(num_generations):
            mutated = _mutate(best.config, supernet)
            penalised, memory, val_loss = _score(mutated)
            if penalised < best.penalised_loss:
                best = PruneResult(
                    config=copy.deepcopy(mutated),
                    memory_bytes=memory,
                    val_loss=val_loss,
                    penalised_loss=penalised,
                )
    elif method not in {"sample", "evolution"}:
        raise ValueError(f"unsupported method: {method}")

    assert best is not None
    supernet.set_active_subnet(ks=best.config["ks"], e=best.config["e"], d=best.config["d"])
                                                                          
    if len(supernet.runtime_depth) != len(original_depth):
        supernet.runtime_depth = original_depth
    return best
