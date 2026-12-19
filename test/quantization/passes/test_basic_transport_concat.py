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

"""Independent Clamp requests and reachable ranges of mixed-grid Concat."""

from __future__ import annotations

import unittest
from itertools import product

import numpy as np

import torch
import torch.ao.quantization.fx._decomposed  # Register explicit Q/DQ.
from tico.circle import extract_by_tensor_indices
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.utils.errors import NotYetSupportedError

from test.quantization.passes.basic_transport import assert_grid, export_basic


def _int16(value, scale):
    return torch.fake_quantize_per_tensor_affine(value, scale, 0, -32768, 32767)


class _ClampRequests(torch.nn.Module):
    def __init__(self, anchor, reshape, explicit_first, scale=0.125):
        super().__init__()
        self.anchor = anchor
        self.reshape = reshape
        self.explicit_first = explicit_first
        self.scale = scale

    def forward(self, x):
        if self.anchor:
            x = torch.fake_quantize_per_tensor_affine(x, 0.125, 128, 0, 255)
        y = x.clamp(-0.625, 0.625)
        if self.reshape:
            y = y.reshape(2, 2)

        def explicit():
            q = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                y, self.scale, 0, -32768, 32767, torch.int16
            )
            return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                q, self.scale, 0, -32768, 32767, torch.int16
            )

        if self.explicit_first:
            restored = explicit()
            return _int16(y, 0.125), restored
        return _int16(y, 0.125), explicit()


class _NestedConcat(torch.nn.Module):
    def __init__(self, lower, coarse_first):
        super().__init__()
        self.lower = lower
        self.coarse_first = coarse_first

    def forward(self, x, y):
        a = torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)
        b = torch.fake_quantize_per_tensor_affine(y, 0.25, 128, 0, 255)
        c = torch.cat((a, b), dim=1)
        if self.coarse_first:
            coarse, fine = _int16(c, 0.25), _int16(c, 0.125)
        else:
            fine, coarse = _int16(c, 0.125), _int16(c, 0.25)
        outer = torch.cat((c, c), dim=0)
        return torch.clamp(outer, self.lower, 1.125), fine, coarse


class BasicTransportConcatTest(unittest.TestCase):
    def test_unanchored_storage_agrees_despite_distinct_quantizers(self):
        x = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
        for anchor, reshape, first, opt in product((False, True), repeat=4):
            with self.subTest(
                anchor=anchor, reshape=reshape, explicit_first=first, optimize=opt
            ):
                model = _ClampRequests(anchor, reshape, first).eval()
                runtime = CircleReferenceRuntime(
                    export_basic(model, (x,), optimize=opt)
                )
                (source,) = runtime.input_tensors
                assert_grid(
                    self, source, (1, 4), 0.125, np.uint8 if anchor else np.int16
                )
                outputs = runtime.run(
                    [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                for tensor, actual, expected in zip(
                    runtime.output_tensors, outputs, model(x), strict=True
                ):
                    assert_grid(self, tensor, (2, 2) if reshape else (1, 4), 0.125)
                    np.testing.assert_array_equal(actual, expected.numpy())

    def test_unanchored_different_grids_still_conflict(self):
        model = _ClampRequests(False, True, False, scale=0.25).eval()
        with self.assertRaisesRegex(
            NotYetSupportedError, "Ambiguous transport source.*incompatible unanchored"
        ):
            export_basic(model, (torch.zeros(1, 4),))

    def test_nested_concat_ignores_unreachable_lower_bound(self):
        codes = np.arange(256, dtype=np.uint8).reshape(1, 256)
        centered = torch.from_numpy(codes).float() - 128
        x, y = centered * 0.5, centered * 0.25
        for lower, first, opt in product(
            (-70.0, -70.0625, None), (False, True), (False, True)
        ):
            with self.subTest(lower=lower, coarse_first=first, optimize=opt):
                model = _NestedConcat(lower, first).eval()
                doc = export_basic(model, (x, y), optimize=opt)
                runtime = CircleReferenceRuntime(doc)
                for tensor, scale in zip(
                    runtime.input_tensors, (0.5, 0.25), strict=True
                ):
                    assert_grid(self, tensor, (1, 256), scale, np.uint8)
                expected = model(x, y)
                outputs = runtime.run(
                    [x.numpy(), y.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                for tensor, actual, ref, scale in zip(
                    runtime.output_tensors,
                    outputs,
                    expected,
                    (0.125, 0.125, 0.25),
                    strict=True,
                ):
                    assert_grid(self, tensor, tuple(ref.shape), scale)
                    np.testing.assert_array_equal(actual, ref.numpy())

                # The integer runtime only supports the paths before MINIMUM/MAXIMUM.
                ids = runtime.program.outputs[1:]
                prefix = extract_by_tensor_indices(doc, to_tensors=ids)
                native = CircleReferenceRuntime(prefix.document).run(
                    [codes, codes], mode=ExecutionMode.NATIVE
                )
                for index, ref, scale in zip(
                    ids, expected[1:], (0.125, 0.25), strict=True
                ):
                    actual = native.outputs[prefix.source_boundary.outputs.index(index)]
                    np.testing.assert_array_equal(
                        actual, (ref.numpy() / scale).astype(np.int16)
                    )

    def test_reachable_off_grid_lower_bound_cannot_preserve_raw_values(self):
        model = _NestedConcat(-63.0625, False).eval()
        # U8 code 0 reaches -64. Neither available grid can encode -63.0625.
        with self.assertRaisesRegex(NotYetSupportedError, "raw values"):
            export_basic(model, (torch.full((1, 256), -64.0), torch.zeros(1, 256)))

    def test_range_containment_alone_cannot_preserve_raw_concat(self):
        class Inexact(torch.nn.Module):
            def forward(self, x, y):
                a = torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)
                b = torch.fake_quantize_per_tensor_affine(y, 0.25, 128, 0, 255)
                c = torch.cat((a, b), dim=1)
                return c, _int16(c, 0.375), _int16(c, 0.75)

        # Both INT16 ranges cover [-64, 63.5], neither grid can store 0.25.
        inputs = (torch.tensor([[0.5, -0.5]]), torch.tensor([[0.25, -0.25]]))
        with self.assertRaisesRegex(NotYetSupportedError, "Concat.*no safe domain"):
            export_basic(Inexact().eval(), inputs)
