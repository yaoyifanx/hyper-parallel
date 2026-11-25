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
"""The only MoonEP dependency portal for in-repository multicore stage APIs.

Python API imports do not initialize the native payload; the existing first
operation still owns native-library and SHMEM initialization.
"""
from hyper_parallel.core.multicore.modules.routed_experts.arena import PhaseArena
from hyper_parallel.core.multicore.modules.routed_experts.compute import (
    ExpertState,
    NativeExpertCompute,
    combine,
    combine_gradient,
)
from hyper_parallel.core.multicore.modules.routed_experts.descriptor import RouteDescriptor, RouteEdge
from hyper_parallel.core.multicore.modules.routed_experts.forward import forward_vector_budget
from hyper_parallel.core.multicore.modules.routed_experts.grouped import (
    GroupExchange,
    TileReceiveGeometry,
    prepare_group_exchange,
    submit_group_exchange,
)
from hyper_parallel.core.multicore.modules.routed_experts.ordered_sum import OrderedSumWork, prepare_ordered_sum
from hyper_parallel.core.multicore.modules.routed_experts.readiness import ProducerFence, upload_metadata
from hyper_parallel.core.multicore.modules.routed_experts.transport import (
    PreparedExchange,
    prepare_exchange,
    requires_forward_groups,
    submit_prepared,
    transport_worker_count,
    vector_core_count,
)
from hyper_parallel.core.multicore.modules.routed_experts.workspace import RingSpec, RingWorkspace

__all__ = [
    'ExpertState',
    'GroupExchange',
    'NativeExpertCompute',
    'OrderedSumWork',
    'PhaseArena',
    'PreparedExchange',
    'ProducerFence',
    'RingSpec',
    'RingWorkspace',
    'RouteDescriptor',
    'RouteEdge',
    'TileReceiveGeometry',
    'combine',
    'combine_gradient',
    'forward_vector_budget',
    'prepare_exchange',
    'prepare_group_exchange',
    'prepare_ordered_sum',
    'requires_forward_groups',
    'submit_group_exchange',
    'submit_prepared',
    'transport_worker_count',
    'upload_metadata',
    'vector_core_count',
]
