# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""CPU count-table expert placement; no token transport or parameter resources."""
from __future__ import annotations

from numbers import Integral

import numpy as np
import torch


def _cpu_transfer_quotas(home_totals: np.ndarray, targets: np.ndarray, fill: bool) -> np.ndarray:
    """Preserve first-rank tie breaking without batch-index arrays inside the small greedy loop."""
    ranks = home_totals.shape[0]
    balance = (home_totals.sum(axis=1) - targets).tolist()
    quotas = np.zeros((ranks, ranks), dtype=np.int64)
    rank_ids = range(ranks)
    for _ in range(ranks - 1):
        source = max(rank_ids, key=balance.__getitem__)
        target = min(rank_ids, key=balance.__getitem__)
        amount = -balance[target] if fill else min(balance[source], -balance[target])
        quotas[source, target] += amount
        balance[source] -= amount
        balance[target] += amount
    return quotas


def _cpu_candidates(totals: np.ndarray, ranks: int, rules: tuple[bool, ...]) -> np.ndarray:
    """Generate deterministic candidates using bounded scalar rounds on the CPU small table."""
    home_count = totals.size // ranks
    rank_ids = np.arange(ranks, dtype=np.int64)
    total = int(totals.sum())
    targets = total // ranks + (rank_ids < total % ranks).astype(np.int64)
    home_totals = totals.reshape(ranks, home_count)
    expert_order = np.argsort(-home_totals.astype(np.float32), axis=1, kind='stable')
    ordered_experts = np.take_along_axis(home_totals, expert_order, axis=1)
    expert_ends = ordered_experts.cumsum(axis=1)[:, :, None]
    candidates = []
    for fill in rules:
        quotas = _cpu_transfer_quotas(home_totals, targets, fill)
        target_order = np.argsort(-quotas.astype(np.float32), axis=1, kind='stable')
        ordered_quotas = np.take_along_axis(quotas, target_order, axis=1)
        target_ends = ordered_quotas.cumsum(axis=1)[:, None, :]
        moved_ordered = np.maximum(
            np.minimum(expert_ends, target_ends)
            - np.maximum(expert_ends - ordered_experts[:, :, None], target_ends - ordered_quotas[:, None, :]),
            0,
        )
        by_expert = np.empty_like(moved_ordered)
        np.put_along_axis(by_expert, target_order[:, None, :], moved_ordered, axis=2)
        moved = np.empty_like(by_expert)
        np.put_along_axis(moved, expert_order[:, :, None], by_expert, axis=1)
        remaining = home_totals - moved.sum(axis=2)
        moved[rank_ids, :, rank_ids] += remaining
        candidates.append(moved.reshape(totals.size, ranks))
    return np.stack(candidates)


def _cpu_candidate_metrics(allocation: np.ndarray, totals: np.ndarray, capacity: int) -> np.ndarray:
    """批量验证 CPU 候选及最小迁移证书；例如两张表返回 [2,6] 指标。"""
    batches, experts, ranks = allocation.shape
    home_count = experts // ranks
    home_ids = np.arange(experts) // home_count
    remote = home_ids[:, None] != np.arange(ranks)[None, :]
    enabled = (allocation > 0) & remote
    incoming = enabled.sum(axis=1)
    outgoing = enabled.reshape(batches, ranks, home_count, ranks).sum(axis=(2, 3))
    total = int(totals.sum())
    targets = total // ranks + (np.arange(ranks) < total % ranks)
    valid = (
        (allocation >= 0).all(axis=(1, 2))
        & (totals >= 0).all()
        & (capacity >= 0)
        & (allocation.sum(axis=2) == totals).all(axis=1)
        & (allocation.sum(axis=1) == targets).all(axis=1)
        & (incoming <= capacity).all(axis=1)
    )
    moved = (allocation * remote).sum(axis=(1, 2))
    peak = np.maximum(incoming.max(axis=1), outgoing.max(axis=1))
    copies = enabled.sum(axis=(1, 2))
    lower_bound = np.maximum(totals.reshape(ranks, home_count).sum(axis=1) - targets, 0).sum()
    certificate = valid & (moved == lower_bound)
    return np.stack((valid, moved, peak, copies, np.broadcast_to(lower_bound, (batches,)), certificate), axis=1).astype(
        np.int64
    )


def select_expert_rank_allocation(counts: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """在 CPU 小计数表上选可行规划，优先采用达到迁移下界的候选。

    Args:
        counts: int64[R,E] 全局源计数；每个 EP rank 从同一次 all-gather 获得。
        capacity: 每卡最多接收的不同远程专家数，默认由调用方设为 E/R。

    Returns:
        CPU 计数表、CPU 分配表、是否使用填满接收卡兜底；逐条路由仍留在设备。

    Raises:
        ValueError: 计数形状、数值或容量不合法。
        RuntimeError: 两个候选均不能同时满足均衡与副本容量。

    Example:
        R=4、E=8、B=2、专家总量为 [0,0,4,4,4,4,4,4] 时，
        部分填充超出副本容量，采用填满接收卡候选，迁移 12 条。
    """
    if counts.ndim != 2 or counts.dtype != torch.int64:
        raise ValueError("MoonEP计数必须是int64[R,E]")
    ranks, experts = counts.shape
    if ranks < 1 or experts < 1 or experts % ranks:
        raise ValueError("MoonEP计数的rank数和专家数必须为正，且专家数能被rank数整除")
    if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 0:
        raise ValueError("MoonEP副本容量必须是非负整数")

    # This synchronous interface serves CPU/native-descriptor consumers.
    # MoonEPExecutor keeps its histogram on device and uses the tensor compiler.
    cpu = counts.cpu()
    source_counts = cpu.numpy()
    if np.any(source_counts < 0):
        raise ValueError("MoonEP源计数必须非负")
    totals = source_counts.sum(axis=0)
    if ranks == 1:
        return cpu, torch.from_numpy(totals.reshape(experts, 1).copy()), False

    # 自然路由通常由第一条候选直接获得 M=M0 证书。只在未获证书时
    # 生成填满接收卡候选，避免每层无条件构造第二张 [E,R] 小表。
    first = _cpu_candidates(totals, ranks, (False,))
    first_score = _cpu_candidate_metrics(first, totals, capacity)
    if first_score[0, 5]:
        return cpu, torch.from_numpy(first[0].copy()), False
    if ranks == 2:
        fallback, fallback_score = first[0], first_score[0]
    else:
        second = _cpu_candidates(totals, ranks, (True,))
        fallback = second[0]
        fallback_score = _cpu_candidate_metrics(second, totals, capacity)[0]
    if not fallback_score[0]:
        raise RuntimeError(
            f"MoonEP快速规划无法满足均衡及副本容量 B={capacity}；"
            f"候选指标={[first_score[0].tolist(), fallback_score.tolist()]}"
        )
    return cpu, torch.from_numpy(fallback.copy()), True
