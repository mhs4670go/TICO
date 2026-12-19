# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent Clamp observers and layout paths in the basic transport plan."""

from __future__ import annotations

import unittest
from itertools import product

import numpy as np
import torch
from tico.circle import extract_by_operator_indices
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode

from test.quantization.passes.basic_transport import assert_grid, export_basic
from test.quantization.passes.test_transport_domain_export import _TransportSiblings


def _int16(value, step):
    return torch.fake_quantize_per_tensor_affine(value, step, 0, -32768, 32767)


class _ConsecutiveClamps(torch.nn.Module):
    def __init__(self, step, branches, limit, *, reshape=False):
        super().__init__()
        self.step = step
        self.branches = branches
        self.limit = limit
        self.reshape = reshape

    def forward(self, value):
        x = torch.fake_quantize_per_tensor_affine(value, 0.5, 128, 0, 255)
        c = x.clamp(-0.625, 0.625)
        if self.branches == "b":
            return (_int16(c, 0.125),)
        d = c.reshape(16, 16) if self.reshape else c
        if self.limit is not None:
            d = d.clamp(-self.limit, self.limit)
        if self.branches == "a":
            return (_int16(d, self.step),)
        if self.branches == "ba":
            b = _int16(c, 0.125)
            return _int16(d, self.step), b
        return _int16(d, self.step), _int16(c, 0.125)


class BasicTransportClampTest(unittest.TestCase):
    def _check_clamps(self, step, branches, limit, optimize):
        codes = np.arange(256, dtype=np.uint8).reshape(1, 256)
        value = torch.from_numpy((codes.astype(np.float32) - 128) * 0.5)
        model = _ConsecutiveClamps(step, branches, limit).eval()
        expected = model(value)
        document = export_basic(model, (value,), optimize=optimize)
        runtime = CircleReferenceRuntime(document)
        program = runtime.program
        (source,) = program.inputs
        assert_grid(self, program.tensor(source), (1, 256), 0.5, np.uint8)
        actual = runtime.run([value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE).outputs

        # At .25 the original FQ rounds the tie to even. At .375 rounding
        # .625 first to the input grid would give code 1 instead of 2.
        grids = []
        if "a" in branches:
            grids.append((step, 1 if limit == 0.25 else 2))
        if "b" in branches:
            grids.append((0.125, 5))
        producers = {op.outputs[0]: op for op in program.operators}
        for index, result, reference, (scale, endpoint) in zip(
            program.outputs, actual, expected, grids, strict=True
        ):
            assert_grid(self, program.tensor(index), (1, 256), scale)
            np.testing.assert_array_equal(result, reference.numpy())

            # The reference runtime only supports the QUANTIZE prefix in
            # NATIVE mode. Verify the saved integer bounds and apply those
            # payloads to its actual codes independently of fake execution.
            lower = producers[index]
            self.assertEqual(lower.name, "MAXIMUM")
            upper = producers[lower.inputs[0]]
            self.assertEqual(upper.name, "MINIMUM")
            conversion = producers[upper.inputs[0]]
            self.assertEqual(conversion.name, "QUANTIZE")
            self.assertEqual(conversion.inputs, (source,))
            lo = program.tensor(lower.inputs[1]).constant
            hi = program.tensor(upper.inputs[1]).constant
            assert lo is not None and hi is not None
            np.testing.assert_array_equal(lo, np.int16(-endpoint))
            np.testing.assert_array_equal(hi, np.int16(endpoint))

            prefix = extract_by_operator_indices(document, [conversion.index]).document
            (converted,) = (
                CircleReferenceRuntime(prefix)
                .run([codes], mode=ExecutionMode.NATIVE)
                .outputs
            )
            np.testing.assert_array_equal(
                np.clip(converted, lo, hi), reference.numpy() / scale
            )

    def test_consecutive_clamps_preserve_each_observer(self):
        for step in (0.25, 0.375):
            for branches in ("a", "b", "ab", "ba"):
                for optimize in (False, True):
                    with self.subTest(step=step, branches=branches, optimize=optimize):
                        self._check_clamps(step, branches, 1.0, optimize)

    def test_absent_and_actually_clipping_second_clamp(self):
        for step in (0.25, 0.375):
            for limit in (None, 0.25):
                with self.subTest(step=step, limit=limit):
                    self._check_clamps(step, "ab", limit, True)

    def test_clamp_after_reshape_preserves_endpoint(self):
        value = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256) * 0.5
        for step, limit, branches in product((0.25, 0.375), (1.0, 0.25), ("a", "ab")):
            with self.subTest(step=step, limit=limit, branches=branches):
                model = _ConsecutiveClamps(step, branches, limit, reshape=True).eval()
                runtime = CircleReferenceRuntime(export_basic(model, (value,)))
                (source,) = runtime.input_tensors
                assert_grid(self, source, (1, 256), 0.5, np.uint8)
                outputs = runtime.run(
                    [value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                for tensor, actual, reference, scale in zip(
                    runtime.output_tensors,
                    outputs,
                    model(value),
                    (step, 0.125) if branches == "ab" else (step,),
                    strict=True,
                ):
                    assert_grid(self, tensor, reference.shape, scale)
                    np.testing.assert_array_equal(actual, reference.numpy())

    def test_reshape_with_direct_anchor_in_both_orders(self):
        value = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
        codes = np.array([[126, 127, 129, 130]], dtype=np.uint8)
        for first in (False, True):
            for optimize in (False, True):
                with self.subTest(direct_first=first, optimize=optimize):
                    model = _TransportSiblings("reshape", direct_first=first).eval()
                    runtime = CircleReferenceRuntime(
                        export_basic(model, (value,), optimize=optimize)
                    )
                    program = runtime.program
                    (source,) = program.inputs
                    fine, direct = program.outputs
                    for index in (source, direct):
                        assert_grid(self, program.tensor(index), (1, 4), 0.5, np.uint8)
                    assert_grid(self, program.tensor(fine), (2, 2), 0.125, np.uint8)
                    result, unchanged = runtime.run(
                        [codes], mode=ExecutionMode.NATIVE
                    ).outputs
                    np.testing.assert_array_equal(result, [[120, 124], [132, 136]])
                    np.testing.assert_array_equal(unchanged, codes)
