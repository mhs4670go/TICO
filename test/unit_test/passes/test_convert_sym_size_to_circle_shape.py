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

import unittest

import tico
import torch
from tico.passes.convert_sym_size_to_circle_shape import ConvertSymSizeToCircleShape

from test.modules.op.div import DivByDynamicSize


class ConvertSymSizeToCircleShapeTest(unittest.TestCase):
    def _export(self, x):
        model = DivByDynamicSize().eval()
        return torch.export.export(
            model, (x,), dynamic_shapes=model.get_dynamic_shapes()
        )

    def test_only_scalar_results_share_a_scalar_size(self):
        ep = self._export(torch.tensor([3.0, 2.0])).run_decompositions()
        transform = ConvertSymSizeToCircleShape()
        self.assertTrue(transform.call(ep).modified)
        self.assertFalse(transform.call(ep).modified)
        output = next(n for n in ep.graph.nodes if n.op == "output")
        first, reverse, vector, reverse_vector, scaled, scaled_vector = output.args[0]
        size = vector.args[1]
        self.assertIs(reverse_vector.args[0], size)
        self.assertIn(size, scaled_vector.args)
        self.assertEqual(size.target, torch.ops.aten.slice.Tensor)
        self.assertEqual(size.meta["val"].shape, (1,))
        scalar = first.args[1]
        self.assertIs(reverse.args[0], scalar)
        self.assertIn(scalar, scaled.args)
        self.assertEqual(scalar.target, torch.ops.aten.reshape.default)
        self.assertEqual(scalar.args, (size, []))
        self.assertEqual(scalar.meta["val"].shape, ())
        self.assertEqual(scalar.meta["val"].dtype, torch.int32)

    def test_scalar_and_vector_circle_outputs(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for dtype in (torch.int32, torch.float32):
            for default in (torch.float32, torch.float64):
                with self.subTest(dtype=dtype, default=default):
                    self._check_circle_outputs(dtype, default)

    def _check_circle_outputs(self, dtype, default):
        torch.set_default_dtype(torch.float32)
        x = torch.tensor([3, 2], dtype=dtype)
        ep = self._export(x)
        first = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.div.Tensor)
        if not first.meta["val"].is_floating_point():
            # Legacy exporters can lose true division's floating result dtype.
            with self.assertRaisesRegex(RuntimeError, "True division.*dtype"):
                tico.convert_from_exported_program(ep)
            return
        values = (x, x.repeat(2))
        expected = [DivByDynamicSize()(value) for value in values]
        torch.set_default_dtype(default)
        converted = tico.convert_from_exported_program(ep)
        for value, reference in zip(values, expected):
            actual = tuple(torch.from_numpy(v) for v in converted(value))
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
