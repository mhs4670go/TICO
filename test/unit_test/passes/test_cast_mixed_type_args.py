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

import tempfile
import unittest
from pathlib import Path

import tico
import torch
from tico.passes.cast_mixed_type_args import (
    CastMixedTypeArgs,
    PreserveTrueDivisionDtype,
)

COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")


class _Compare(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        return self.op(x, 256), self.op(x, 0.5)


class _CompareTensors(torch.nn.Module):
    def forward(self, x, y):
        return tuple(getattr(torch, name)(x, y) for name in COMPARISONS)


class CastMixedTypeArgsTest(unittest.TestCase):
    def test_scalar_promotion(self):
        for name in COMPARISONS:
            with self.subTest(op=name):
                self._check_promotion(
                    getattr(torch, name), getattr(torch.ops.aten, name)
                )

    def _check_promotion(self, op, overloads):
        for x in (
            torch.tensor(0, dtype=torch.uint8),
            torch.tensor([0, 256], dtype=torch.int32),
        ):
            with self.subTest(dtype=x.dtype):
                model = _Compare(op).eval()
                ep = torch.export.export(model, (x,))
                comparisons = {
                    n.args[1]: n for n in ep.graph.nodes if n.target == overloads.Scalar
                }
                integer, fractional = comparisons[256], comparisons[0.5]
                source = integer.args[0]

                # Strict export must keep the integer literal. Only the fractional
                # comparison needs a cast of the shared input.
                CastMixedTypeArgs().call(ep)
                ep.validate()
                self.assertEqual(integer.target, overloads.Scalar)
                self.assertEqual(fractional.target, overloads.Scalar)
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1], 256)
                cast = fractional.args[0]
                self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
                self.assertIs(cast.args[0], source)
                self.assertEqual(cast.meta["val"].dtype, torch.get_default_dtype())

                relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
                self.assertTrue(relaxed.call(ep).modified)
                self.assertEqual(integer.target, overloads.Tensor)
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1].dtype, x.dtype)
                self.assertEqual(integer.args[1].shape, ())
                self.assertEqual(integer.meta["val"].dtype, torch.bool)
                self.assertEqual(integer.meta["val"].shape, x.shape)
                self.assertEqual(fractional.target, overloads.Scalar)
                self.assertEqual(fractional.args[1], 0.5)
                self.assertFalse(relaxed.call(ep).modified)
                actual = torch.fx.Interpreter(ep.graph_module).run(x)
                torch.testing.assert_close(actual, model(x), atol=0, rtol=0)

    def test_both_tensor_operands_need_casts(self):
        args = (
            torch.tensor([-1, 0, 1, 127], dtype=torch.int8),
            torch.tensor([0, 0, 1, 255], dtype=torch.uint8),
        )
        model = _CompareTensors()
        for strict in (True, False):
            with self.subTest(strict=strict):
                ep = torch.export.export(model, args)
                cast = CastMixedTypeArgs(strict)
                self.assertTrue(cast.call(ep).modified)
                ep.validate()
                inputs = [n for n in ep.graph.nodes if n.op == "placeholder"]
                for name in COMPARISONS:
                    with self.subTest(op=name):
                        target = getattr(torch.ops.aten, name).Tensor
                        comparison = next(
                            n for n in ep.graph.nodes if n.target == target
                        )
                        for i, operand in enumerate(comparison.args):
                            self.assertEqual(
                                operand.target, torch.ops.aten._to_copy.default
                            )
                            self.assertIs(operand.args[0], inputs[i])
                            self.assertEqual(operand.meta["val"].dtype, torch.int16)
                        self.assertEqual(comparison.meta["val"].dtype, torch.bool)
                self.assertFalse(cast.call(ep).modified)
                torch.testing.assert_close(
                    ep.module()(*args), model(*args), atol=0, rtol=0
                )

    def test_maximum_promotes_only_mixed_operands(self):
        class Maximum(torch.nn.Module):
            def forward(self, x, y, z):
                return torch.maximum(x, y), torch.maximum(x, z)

        model = Maximum().eval()
        args = (
            torch.tensor([[-1], [127]], dtype=torch.int8),
            torch.tensor([0, 255], dtype=torch.uint8),
            torch.tensor([0, 1], dtype=torch.int8),
        )
        ep = torch.export.export(model, args)
        x, y, z = (n for n in ep.graph.nodes if n.op == "placeholder")
        cast = CastMixedTypeArgs()
        self.assertTrue(cast.call(ep).modified)
        ep.validate()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        mixed, same = output.args[0]
        self.assertEqual(mixed.target, torch.ops.aten.maximum.default)
        self.assertEqual(same.target, torch.ops.aten.maximum.default)
        for operand, source in zip(mixed.args, (x, y)):
            self.assertEqual(operand.target, torch.ops.aten._to_copy.default)
            self.assertIs(operand.args[0], source)
            self.assertEqual(operand.meta["val"].dtype, torch.int16)
        self.assertEqual(mixed.meta["val"].dtype, torch.int16)
        self.assertEqual(mixed.meta["val"].shape, (2, 2))
        self.assertEqual(same.args, (x, z))
        self.assertFalse(cast.call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), model(*args), atol=0, rtol=0)

    def test_true_division_preserves_exported_dtype_and_other_users(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y, z):
                return x / y, x + y, z / z

        args = (
            torch.tensor([[-3], [3]], dtype=torch.int32),
            torch.tensor([2, -4], dtype=torch.int32),
            torch.tensor([1.0, 2.0], dtype=torch.float32),
        )
        model = Divide().eval()
        expected = model(*args)
        ep = torch.export.export(model, args)
        x, y, z = (n for n in ep.graph.nodes if n.op == "placeholder")
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        cast = CastMixedTypeArgs()
        self.assertTrue(cast.call(ep).modified)
        ep.validate()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        quotient, total, floating = output.args[0]
        for operand, source in zip(quotient.args, (x, y)):
            self.assertEqual(operand.target, torch.ops.aten._to_copy.default)
            self.assertIs(operand.args[0], source)
            self.assertEqual(operand.meta["val"].dtype, expected[0].dtype)
        self.assertEqual(quotient.meta["val"].shape, (2, 2))
        self.assertEqual(total.args, (x, y))
        self.assertEqual(floating.args, (z, z))
        self.assertFalse(cast.call(ep).modified)
        self.assertFalse(CastMixedTypeArgs(False).call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), expected, atol=0, rtol=0)

    def test_integer_literal_divisor_uses_exported_dtype(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                return x / 2

        model = Divide().eval()
        x = torch.tensor([-3, 3], dtype=torch.int64)
        expected = model(x)
        ep = torch.export.export(model, (x,))
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        strict = CastMixedTypeArgs()
        self.assertTrue(strict.call(ep).modified)
        self.assertFalse(strict.call(ep).modified)
        ep.validate()
        relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
        self.assertTrue(relaxed.call(ep).modified)
        self.assertFalse(relaxed.call(ep).modified)
        div = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.div.Tensor)
        self.assertEqual(div.args[1].dtype, expected.dtype)
        (actual,) = torch.fx.Interpreter(ep.graph_module).run(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_nondefault_arithmetic_literals_are_materialized_once(self):
        class Arithmetic(torch.nn.Module):
            def forward(self, x):
                return x + 1, torch.ops.aten.sub.Tensor(0.5001, x[0]), x * 2.0001, x**3

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        x = torch.tensor([1.5, 2.0])
        model = Arithmetic().eval()
        ep = torch.export.export(model, (x,))
        expected = model(x)
        torch.set_default_dtype(torch.float64)

        strict = CastMixedTypeArgs()
        before = str(ep.graph)
        self.assertFalse(strict.call(ep).modified)
        self.assertEqual(str(ep.graph), before)
        ep.validate()

        relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
        self.assertTrue(relaxed.call(ep).modified)
        self.assertFalse(relaxed.call(ep).modified)
        output = next(n for n in ep.graph.nodes if n.op == "output")
        add, sub, mul, power = output.args[0]
        for literal in (add.args[1], sub.args[0], mul.args[1]):
            self.assertIsInstance(literal, torch.Tensor)
            self.assertEqual(literal.dtype, x.dtype)
            self.assertEqual(literal.shape, ())
        self.assertIsInstance(power.args[1], int)
        actual = torch.fx.Interpreter(ep.graph_module).run(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_arithmetic_after_division_preserves_exported_dtype(self):
        class Divide(torch.nn.Module):
            offset: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("offset", torch.tensor([3, -5]))

            def forward(self, x):
                q = x / 2
                return (
                    q + 1,
                    x[0] / 2 + 1.0,
                    q - 0.5001,
                    q * 2.0001,
                    q**2,
                    q**3,
                    torch.where((self.offset / 2 + 1) > 0, q, q + q),
                    x + x,
                )

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        x = torch.tensor([3, 4])
        model = Divide().eval()
        expected = model(x)
        for dtype in (torch.float64, torch.float16):
            with self.subTest(default=dtype):
                torch.set_default_dtype(torch.float32)
                ep = torch.export.export(model, (x,))
                torch.set_default_dtype(dtype)
                converted = tico.convert_from_exported_program(ep)
                actual = tuple(torch.from_numpy(v) for v in converted(x))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(torch.get_default_dtype(), dtype)

    def test_scalar_numerator_casts_only_the_integer_divisor(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return torch.div(2, x), torch.div(2, y), x / y, x + 1

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        args = (torch.tensor([3, -4]), torch.tensor([3.0, -4.0]))
        model = Divide().eval()
        expected = model(*args)
        ep = torch.export.export(model, args)
        preserve = PreserveTrueDivisionDtype()
        self.assertFalse(preserve.call(ep).modified)
        torch.set_default_dtype(torch.float64)
        self.assertTrue(preserve.call(ep).modified)
        ep.validate()
        x, y = (n for n in ep.graph.nodes if n.op == "placeholder")
        output = next(n for n in ep.graph.nodes if n.op == "output")
        quotient, floating, mixed, total = output.args[0]
        literal, cast = quotient.args
        self.assertEqual(literal, 2)
        self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
        self.assertEqual(cast.args, (x,))
        self.assertEqual(cast.meta["val"].dtype, torch.float32)
        self.assertEqual(floating.args, (2, y))
        self.assertEqual(mixed.args, (x, y))
        self.assertIs(total.args[0], x)
        self.assertFalse(preserve.call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), expected, atol=0, rtol=0)

    def test_pre_decomposition_keeps_symbolic_sizes_on_either_side(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                n = x.size(0)
                return (
                    x / n,
                    torch.div(n, x),
                    torch.div(x, 2, rounding_mode="trunc"),
                    x + 1,
                )

        args = (torch.tensor([-3, 3]),)
        model = Divide().eval()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        expected = model(*args)
        ep = torch.export.export(
            model, args, dynamic_shapes=({0: torch.export.Dim("batch", max=8)},)
        )
        preserve = PreserveTrueDivisionDtype()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        quotient, reverse, rounded, total = output.args[0]
        if quotient.meta["val"].dtype == torch.int64:
            # Some legacy exporters lose the floating dtype for a SymInt divisor.
            with self.assertRaisesRegex(RuntimeError, "True division.*torch.int64"):
                tico.convert_from_exported_program(ep)
            return
        self.assertFalse(preserve.call(ep).modified)
        x, size = quotient.args
        torch.set_default_dtype(torch.float64)
        self.assertTrue(preserve.call(ep).modified)
        ep.validate()
        for cast in (quotient.args[0], reverse.args[1]):
            self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
            self.assertEqual(cast.args, (x,))
            self.assertEqual(cast.meta["val"].dtype, expected[0].dtype)
        self.assertIs(quotient.args[1], size)
        self.assertIs(reverse.args[0], size)
        self.assertIs(rounded.args[0], x)
        self.assertIs(total.args[0], x)
        self.assertFalse(preserve.call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), expected, atol=0, rtol=0)

    def test_reciprocal_casts_only_integral_inputs(self):
        class Reciprocal(torch.nn.Module):
            def forward(self, x, y):
                return x.reciprocal(), torch.reciprocal(y), x

        model = Reciprocal().eval()
        for dtype in (torch.int32, torch.bool):
            with self.subTest(dtype=dtype):
                args = (torch.tensor([0, -3], dtype=dtype), torch.tensor([2.0, 4.0]))
                ep = torch.export.export(model, args)
                preserve = PreserveTrueDivisionDtype()
                self.assertTrue(preserve.call(ep).modified)
                self.assertFalse(preserve.call(ep).modified)
                ep.validate()
                x, y = (n for n in ep.graph.nodes if n.op == "placeholder")
                output = next(n for n in ep.graph.nodes if n.op == "output")
                reciprocal, floating, shared = output.args[0]
                cast = reciprocal.args[0]
                self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
                self.assertEqual(cast.args, (x,))
                self.assertEqual(cast.meta["val"].dtype, reciprocal.meta["val"].dtype)
                self.assertEqual(floating.args, (y,))
                self.assertIs(shared, x)
                torch.testing.assert_close(
                    ep.module()(*args), model(*args), atol=0, rtol=0
                )

    def test_reverse_division_preserves_scalar_multipliers(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return (
                    2 / x,
                    2.0001 / x[0],
                    2 / x + 1,
                    2.0001 / x[0] - 0.5,
                    y * 2.0001,
                    x * 2,
                )

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        model = Divide().eval()
        args = (torch.tensor([4, 0, -3]), torch.tensor(0.5))
        expected = model(*args)
        for dtype in (torch.float64, torch.float16):
            with self.subTest(default=dtype):
                torch.set_default_dtype(torch.float32)
                ep = torch.export.export(model, args)
                torch.set_default_dtype(dtype)
                converted = tico.convert_from_exported_program(ep)
                actual = tuple(torch.from_numpy(v) for v in converted(*args))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_true_division_reads_alias_after_in_place_update(self):
        class Divide(torch.nn.Module):
            def forward(self, x, divisor):
                base = x.clone()
                view = base.view(-1)
                base.add_(2)
                return view / divisor, view / 2, torch.div(2, view), 2 / view

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        model = Divide().eval()
        args = (torch.tensor([1, 3]), torch.tensor([2.0, 2.0]))
        expected = model(*args)
        ep = torch.export.export(model, args)
        torch.set_default_dtype(torch.float64)
        converted = tico.convert_from_exported_program(ep)
        actual = tuple(torch.from_numpy(v) for v in converted(*args))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_true_division_rejects_integral_result_metadata(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                return x / 2

        ep = torch.export.export(Divide(), (torch.tensor([1, 3]),))
        div = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.div.Tensor)
        for dtype in (torch.int64, torch.bool):
            div.meta["val"] = div.meta["val"].to(dtype)
            for transform in (
                PreserveTrueDivisionDtype(),
                CastMixedTypeArgs(),
                CastMixedTypeArgs(False),
            ):
                with self.subTest(dtype=dtype, transform=transform):
                    with self.assertRaisesRegex(RuntimeError, "True division.*dtype"):
                        transform.call(ep)

    def test_dynamic_division_preserves_floating_results(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                return x.float() / x.size(0)

        model = Divide().eval()
        x = torch.tensor([1, 3])
        ep = torch.export.export(
            model, (x,), dynamic_shapes=({0: torch.export.Dim("batch", max=8)},)
        )
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        converted = tico.convert_from_exported_program(ep)
        for value in (x, x.repeat(2)):
            torch.testing.assert_close(
                torch.from_numpy(converted(value)), model(value), atol=0, rtol=0
            )

    def test_public_conversion_preserves_division_dtype_across_decomposition(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return (
                    torch.div(input=x, other=2),
                    torch.divide(x, y),
                    torch.true_divide(x, y),
                    torch.div(2, x),
                    torch.ops.aten.divide.Tensor(-3, y),
                    torch.true_divide(2.5, x),
                    x + y,
                )

        args = (torch.tensor([[-3], [3]]), torch.tensor([2, -4]))
        model = Divide().eval()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        expected = model(*args)
        ep = torch.export.export(model, args)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "divide.pt2"
            torch.export.save(ep, path)
            torch.set_default_dtype(torch.float64)
            for converted in (
                tico.convert_from_exported_program(ep),
                tico.convert_from_pt2(path),
            ):
                actual = tuple(torch.from_numpy(v) for v in converted(*args))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(torch.get_default_dtype(), torch.float64)

    def test_mixed_integer_true_division(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return x / y

        model = Divide().eval()
        x = torch.tensor([-3, 3], dtype=torch.int8)
        y = torch.tensor([2, 2], dtype=torch.uint8)
        expected = model(x, y)
        converted = tico.convert(model, (x, y))
        actual = torch.from_numpy(converted(x, y))
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_mixed_dtype_constant_buffers(self):
        class CompareBuffers(torch.nn.Module):
            a: torch.Tensor
            b: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "a", torch.tensor([-1, 0, 1, 127], dtype=torch.int8)
                )
                self.register_buffer(
                    "b", torch.tensor([0, 0, 1, 255], dtype=torch.uint8)
                )

            def forward(self, x):
                return x * (self.a < self.b).float()

        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        converted = tico.convert(CompareBuffers().eval(), (x,))
        torch.testing.assert_close(
            torch.from_numpy(converted(x)),
            torch.tensor([1.0, 0.0, 0.0, 4.0]),
            atol=0,
            rtol=0,
        )

    def test_same_dtype_tensor_comparisons_are_unchanged(self):
        args = (torch.tensor([1, 2]), torch.tensor([2, 2]))
        ep = torch.export.export(_CompareTensors(), args)
        before = str(ep.graph)
        for strict in (True, False):
            self.assertFalse(CastMixedTypeArgs(strict).call(ep).modified)
            self.assertEqual(str(ep.graph), before)
            ep.validate()

    def test_float_threshold_with_nondefault_dtype(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for name in COMPARISONS:
            with self.subTest(op=name):
                self._check_threshold(getattr(torch, name))

    def _check_threshold(self, op):
        class Threshold(torch.nn.Module):
            def forward(self, x):
                return op(x, 0.5001)

        model = Threshold().eval()
        x = torch.tensor([0.5, 0.5001, 0.6], dtype=torch.float32)
        for dtype in (torch.float64, torch.float16):
            with self.subTest(default_dtype=dtype):
                torch.set_default_dtype(dtype)
                ep = torch.export.export(model, (x,))
                self.assertFalse(CastMixedTypeArgs().call(ep).modified)
                # A float16 intermediate would round the threshold down to 0.5.
                converted = tico.convert(model, (x,))
                torch.testing.assert_close(
                    torch.from_numpy(converted(x)), model(x), atol=0, rtol=0
                )
