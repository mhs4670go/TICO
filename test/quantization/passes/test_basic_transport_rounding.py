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

"""Quantizer-specific Clamp endpoints and generated Circle requantization."""

import unittest
from itertools import product

import numpy as np

import torch
import torch.ao.quantization.fx._decomposed  # Register explicit Quantize.
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode

from test.quantization.passes.basic_transport import assert_grid, export_basic


def _codes(value, scale):
    return torch.ops.quantized_decomposed.quantize_per_tensor.default(
        value, scale, 0, -32768, 32767, torch.int16
    )


class _DecimalClamp(torch.nn.Module):
    single: torch.Tensor
    double_scale: torch.Tensor
    zp: torch.Tensor

    def __init__(self, codes_first):
        super().__init__()
        self.codes_first = codes_first
        self.register_buffer("single", torch.tensor(0.03, dtype=torch.float32))
        self.register_buffer("double_scale", torch.tensor(0.03, dtype=torch.float64))
        self.register_buffer("zp", torch.tensor(0, dtype=torch.int32))

    def _fake(self, c):
        scalar = torch.fake_quantize_per_tensor_affine(c, 0.03, 0, -32768, 32767)
        single = torch.fake_quantize_per_tensor_affine(
            c, self.single, self.zp, -32768, 32767
        )
        double = torch.fake_quantize_per_tensor_affine(
            c, self.double_scale, self.zp, -32768, 32767
        )
        return scalar, single, double

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, 0.05, 128, 0, 255)
        c = x.clamp(-0.555, 0.555)
        if self.codes_first:
            codes = _codes(c, 0.03)
            return *self._fake(c), codes
        return *self._fake(c), _codes(c, 0.03)


class _InteriorTies(torch.nn.Module):
    def __init__(self, requests):
        super().__init__()
        self.requests = requests

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, 0.005, 128, 0, 255)
        c = x.clamp(-0.6, 0.6)
        outputs = []
        for kind in self.requests:
            if kind == "fq":
                outputs.append(
                    torch.fake_quantize_per_tensor_affine(c, 0.03, 0, -32768, 32767)
                )
            else:
                outputs.append(_codes(c, 0.03))
        return tuple(outputs)


class _LiteralTies(torch.nn.Module):
    literal: torch.Tensor

    def __init__(self, controls):
        super().__init__()
        self.controls = controls
        self.register_buffer("literal", torch.tensor([[0.625, -0.625]]))

    def forward(self, x, y):
        a = torch.fake_quantize_per_tensor_affine(x, 0.125, 128, 0, 255)
        b = torch.fake_quantize_per_tensor_affine(y, 0.25, 128, 0, 255)
        joined = _codes(torch.cat((a, b, self.literal), dim=1), 0.25)
        if self.controls:
            return joined, _codes(self.literal, 0.25), self.literal
        return (joined,)


class BasicTransportRoundingTest(unittest.TestCase):
    def test_tensor_and_scalar_fq_endpoints_are_distinct_from_explicit_q(self):
        x = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256) * 0.05
        for first, optimize in product((False, True), repeat=2):
            with self.subTest(codes_first=first, optimize=optimize):
                model = _DecimalClamp(first).eval()
                # Ask each original operator for its own boundary codes.
                scalar, single, double, codes = model(x)
                expected = (scalar, single, double, codes.float() * 0.03)
                runtime = CircleReferenceRuntime(
                    export_basic(model, (x,), optimize=optimize)
                )
                (source,) = runtime.input_tensors
                assert_grid(self, source, x.shape, 0.05, np.uint8)
                outputs = runtime.run(
                    [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                for tensor, actual, ref in zip(
                    runtime.output_tensors, outputs, expected, strict=True
                ):
                    assert_grid(self, tensor, x.shape, 0.03)
                    np.testing.assert_array_equal(actual, ref.numpy())

    def test_generated_requantization_has_the_same_interior_ties_with_a_sibling(self):
        x = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256) * 0.005
        # Circle divides in FLOAT32 and rounds ties away from zero. Promote
        # before adding 0.5 so values just below a tie stay on the near side.
        scaled = (x.numpy() / np.float32(0.03)).astype(np.float64)
        rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
        expected = np.clip(rounded, -20, 20).astype(np.float32) * np.float32(0.03)
        for requests in (("fq",), ("q",), ("fq", "q"), ("q", "fq")):
            with self.subTest(requests=requests):
                model = _InteriorTies(requests).eval()
                runtime = CircleReferenceRuntime(export_basic(model, (x,)))
                (source,) = runtime.input_tensors
                assert_grid(self, source, x.shape, 0.005, np.uint8)
                outputs = runtime.run(
                    [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                self.assertEqual(len(outputs), len(requests))
                for tensor, actual in zip(runtime.output_tensors, outputs, strict=True):
                    assert_grid(self, tensor, x.shape, 0.03)
                    np.testing.assert_array_equal(actual, expected)

    def test_generated_concat_conversion_matches_dynamic_and_constant_codes(self):
        args = (torch.tensor([[0.625, -0.625]]), torch.tensor([[1.0, -1.0]]))
        # The source Q uses ties-to-even. Once Concat operands are converted
        # by Circle QUANTIZE both dynamic and folded ties round away from zero.
        expected = np.array([[3, -3, 4, -4, 3, -3]], dtype=np.int16)
        for controls, optimize in product((False, True), repeat=2):
            with self.subTest(controls=controls, optimize=optimize):
                model = _LiteralTies(controls).eval()
                eager = model(*args)
                np.testing.assert_array_equal(eager[0].numpy(), [[2, -2, 4, -4, 2, -2]])
                runtime = CircleReferenceRuntime(
                    export_basic(model, args, optimize=optimize)
                )
                x, y = runtime.input_tensors
                assert_grid(self, x, (1, 2), 0.125, np.uint8)
                assert_grid(self, y, (1, 2), 0.25, np.uint8)
                assert_grid(self, runtime.output_tensors[0], (1, 6), 0.25)
                concat = next(
                    op for op in runtime.program.operators if op.name == "CONCATENATION"
                )
                literal = runtime.program.tensor(concat.inputs[2])
                self.assertTrue(literal.is_constant)
                assert_grid(self, literal, (1, 2), 0.25)
                np.testing.assert_array_equal(literal.constant, expected[:, 4:])
                native = runtime.run(
                    [
                        np.array([[133, 123]], dtype=np.uint8),
                        np.array([[132, 124]], dtype=np.uint8),
                    ],
                    mode=ExecutionMode.NATIVE,
                ).outputs
                self.assertEqual(len(native), len(eager))
                np.testing.assert_array_equal(native[0], expected)
                if controls:
                    # Direct evaluation of the original Q and raw float uses
                    # must remain independent of Concat's folded conversion.
                    _, direct, raw = runtime.output_tensors
                    self.assertEqual(direct.dtype, np.int16)
                    self.assertEqual(raw.dtype, np.float32)
                    self.assertIsNone(raw.quantization)
                    np.testing.assert_array_equal(native[1], eager[1].numpy())
                    np.testing.assert_array_equal(native[2], args[0].numpy())
                fake = runtime.run(
                    [value.numpy() for value in args], mode=ExecutionMode.FAKE_QUANTIZE
                )
                np.testing.assert_array_equal(
                    fake.outputs[0], expected * np.float32(0.25)
                )
