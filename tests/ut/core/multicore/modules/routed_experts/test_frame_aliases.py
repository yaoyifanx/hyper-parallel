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
"""Reference identity and lifetime of prepared native compute records."""

from __future__ import annotations

from dataclasses import fields
import gc
import unittest
import weakref

import torch

from hyper_parallel.core.multicore.modules.routed_experts.frame import (
    BackwardWork, ExpertState, ForwardWork, GradientWork, LinearWork,
)
from hyper_parallel.core.multicore.modules.routed_experts.forward import PipelineForwardWork


def _linear(result: torch.Tensor, ready: object) -> LinearWork:
    """Build a real record without submitting device work."""
    return LinearWork(owner=None, x=torch.empty(0), weights=(), weight_table=None, result=result,
                      tasks=None, config=None, schedule_workspace=torch.empty(0), initialized=None,
                      transposed=False, cores=0, ready=ready)


def _gradient(result: torch.Tensor | tuple[torch.Tensor, ...]) -> GradientWork:
    """Retain a mapped or standalone output through its original owner record."""
    return GradientWork(owner=None, x=torch.empty(0), dy=torch.empty(0), result=result, tasks=None,
                        config=None, initialized=None, cores=0)


class TestFrameAliases(unittest.TestCase):
    """Keep aliases read-only and retain every final-reader storage reference."""

    def test_forward_aliases_keep_layout_and_last_reader_alive(self) -> None:
        """Empty and strided tensors retain identity, metadata and ownership."""
        for empty in (False, True):
            for ready in (None, object()):
                value = torch.empty(0, 3) if empty else torch.arange(12).reshape(3, 4).t()
                reference = weakref.ref(value)
                signature = value.shape, value.stride(), value.dtype, value.data_ptr()
                child = _linear(value, ready)
                work = ForwardWork(owner=None, activation=torch.empty(0), state=ExpertState(value, value),
                                   up=child, down=child)
                self.assertIs(work.output, value)
                self.assertIs(work.ready, ready)
                self.assertEqual((work.output.shape, work.output.stride(), work.output.dtype,
                                  work.output.data_ptr()), signature)
                self.assertEqual(len(fields(work)), 6)
                with self.assertRaises(AttributeError):
                    work.output = torch.empty(0)
                del child, value
                gc.collect()
                self.assertIs(work.output, reference())
                del work
                gc.collect()
                self.assertIsNone(reference())

    def test_backward_aliases_preserve_mapped_tuples_and_modes(self) -> None:
        """All pipeline/reuse flags preserve child outputs, fences and tuple identity."""
        for mapped in (False, True):
            for pipeline, consume_z, w2_first, consume_dy in ((False, False, False, False),
                                                           (True, False, False, False),
                                                           (True, True, True, True)):
                values = [torch.empty(0, 3), torch.randn(5, 3), torch.randn(5, 4)]
                da, dx, grad = values
                output = (grad, grad.t()) if mapped else grad
                fence = None if not pipeline else object()
                work = BackwardWork(owner=None, dv=dx, state=ExpertState(dx, grad), dz=grad, activation=da,
                                    da_work=_linear(da, None), dx_work=_linear(dx, fence),
                                    down_work=_gradient(output), gate_work=_gradient(output), pipeline=pipeline,
                                    consume_preactivation=consume_z, w2_before_input_grad=w2_first,
                                    consume_derivative=consume_dy)
                for name, expected in (('da', da), ('output', dx), ('dx', dx), ('ready', fence),
                                       ('gate_gradient', output), ('down_gradient', output)):
                    self.assertIs(getattr(work, name), expected)
                    with self.assertRaises(AttributeError):
                        setattr(work, name, None)
                self.assertEqual(len(fields(work)), 16)
                self.assertNotIn('output', work.__dict__)
                self.assertNotIn('gate_gradient', work.__dict__)

    def test_pipeline_aliases_preserve_saved_state(self) -> None:
        """State remains the only owner slot for input and preactivation."""
        x, z = torch.randn(4, 3), torch.randn(4, 6)
        work = PipelineForwardWork(owner=None, activation=torch.empty(0), output=torch.empty(0), ready=None,
                                   state=ExpertState(x, z), gate=(), down=(), gate_table=None, down_table=None,
                                   tasks=torch.empty(0), config=None, mailboxes=torch.empty(0), initialized=None,
                                   vector_complete=None, vector_stream=None, transposed=False, cores=0)
        self.assertIs(work.inputx, x)
        self.assertIs(work.z, z)
        self.assertEqual(len(fields(work)), 18)
        self.assertNotIn('inputx', work.__dict__)
        self.assertNotIn('z', work.__dict__)
        with self.assertRaises(AttributeError):
            work.z = torch.empty(0)
