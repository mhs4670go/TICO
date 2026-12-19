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


"""Independent numerical checks for planned paths and saved Circle models."""

from __future__ import annotations

import operator
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import tico
import torch
import torch.ao.quantization.fx._decomposed  # Register Q/DQ.
from tico.circle import (
    CircleDocument,
    extract_by_operator_indices,
    extract_by_tensor_indices,
)
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.utils.errors import NotYetSupportedError

from test.quantization.passes.basic_transport import assert_grid, export_basic


def _fq(x, step):
    return torch.fake_quantize_per_tensor_affine(x, step, 0, -32768, 32767)


def _u8(x, step):
    return torch.fake_quantize_per_tensor_affine(x, step, 128, 0, 255)


def _qdq(x, step):
    qd = torch.ops.quantized_decomposed
    args = (step, 0, -32768, 32767, torch.int16)
    return qd.dequantize_per_tensor.default(
        qd.quantize_per_tensor.default(x, *args), *args
    )


def _generated(x, step):
    # Only division happens in FLOAT32. Adding .5 in FLOAT32 can round a
    # predecessor of a half-integer to the wrong side of the boundary.
    scaled = (x.astype(np.float32) / np.float32(step)).astype(np.float64)
    rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    return np.clip(rounded, -32768, 32767).astype(np.int16)


def _codes(x, step):
    return np.rint(x.numpy() / np.float32(step)).astype(np.int16)


class _FloatLayout(torch.nn.Module):
    def __init__(self, step=0.25, permute=False, lo=-0.625, hi=0.625):
        super().__init__()
        self.step = step
        self.permute = permute
        self.lo, self.hi = lo, hi

    def forward(self, x):
        y = x.reshape(2, -1)
        if self.permute:
            y = y.permute(1, 0)
        return (_fq(y.clamp(self.lo, self.hi), self.step),)


class _Joined(torch.nn.Module):
    def __init__(self, bound, order="ab", layout=None, step=0.25, grid=0.5):
        super().__init__()
        self.bound = bound
        self.order = order
        self.layout = layout
        self.step = step
        self.grid = grid

    def forward(self, x):
        v = _u8(x, self.grid)
        a = v.clamp(-0.625, 0.625)
        b = v.clamp(-1.0, 1.0)
        c = torch.cat((a, b), dim=1)
        if self.layout == "split":
            c = torch.split(c, [128, 384], dim=1)[1]
        if self.layout == "permute":
            c = c.reshape(2, 256).permute(1, 0)
        d = c if self.bound is None else c.clamp(-self.bound, self.bound)
        if self.order == "a":
            return (_fq(d, self.step),)
        if self.order == "ba":
            fine = _fq(c, 0.125)
            return _fq(d, self.step), fine
        return _fq(d, self.step), _fq(c, 0.125)


class _Repeated(torch.nn.Module):
    def __init__(self, lower):
        super().__init__()
        self.lower = lower

    def forward(self, x):
        a = _fq(x, 0.125).clamp(-0.625, 0.625)
        return (torch.cat((a, a), dim=0).clamp(self.lower, 0.5),)


class _Tail(torch.nn.Module):
    def __init__(self, lo, hi, grid=0.005, step=0.01):
        super().__init__()
        self.lo, self.hi, self.grid, self.step = lo, hi, grid, step

    def forward(self, x):
        return (_fq(_u8(x, self.grid).clamp(self.lo, self.hi), self.step),)


class _Buffered(torch.nn.Module):
    scale: torch.Tensor
    zero: torch.Tensor

    def __init__(self, reshape, step=0.125):
        super().__init__()
        self.register_buffer("scale", torch.tensor(0.125, dtype=torch.float32))
        self.register_buffer("zero", torch.tensor(0, dtype=torch.int32))
        self.reshape = reshape
        self.step = step

    def forward(self, x):
        y = x.clamp(-0.625, 0.625)
        if self.reshape:
            y = y.reshape(2, 2)
        return (
            torch.fake_quantize_per_tensor_affine(
                y, self.scale, self.zero, -32768, 32767
            ),
            _qdq(y, self.step),
        )


@dataclass(frozen=True)
class _Case:
    name: str
    model: torch.nn.Module
    inputs: np.ndarray
    grid: float | None
    steps: tuple[float, ...]

    def values(self):
        if self.grid is None:
            return torch.from_numpy(self.inputs)
        zero = 128 if self.inputs.dtype == np.uint8 else 0
        return torch.from_numpy(
            (self.inputs.astype(np.float32) - zero) * np.float32(self.grid)
        )

    def expected(self):
        x = self.values()
        eager = self.model(x)
        results = [_codes(t, s) for t, s in zip(eager, self.steps, strict=True)]
        # A generated conversion rounds surviving interior values. Values
        # clipped in the original graph must use the actual source quantizer.
        if isinstance(self.model, _Tail):
            mask = (x <= self.model.lo) | (x >= self.model.hi)
            results[0] = np.where(
                mask.numpy(), results[0], _generated(x.numpy(), self.steps[0])
            )
        if isinstance(self.model, _FloatLayout):
            v = x.reshape(2, -1)
            if self.model.permute:
                v = v.permute(1, 0)
            results[0] = np.where(
                ((v <= self.model.lo) | (v >= self.model.hi)).numpy(),
                results[0],
                _generated(v.numpy(), self.steps[0]),
            )
        return results


def _cases():
    x = np.array([[-1, -0.5, 0.5, 1]], dtype=np.float32)
    yield _Case("A", _FloatLayout(), x, None, (0.25,))
    bounds = np.array([-0.625, -0.125, 0.125, 0.625], dtype=np.float32)
    around = np.stack(
        [np.nextafter(bounds, -np.inf), bounds, np.nextafter(bounds, np.inf)]
    ).reshape(1, -1)
    for permute in (False, True):
        yield _Case(
            f"A-neighbors-{permute}",
            _FloatLayout(permute=permute),
            around,
            None,
            (0.25,),
        )
    yield _Case("A-lower", _FloatLayout(lo=0.625, hi=0.75), around, None, (0.25,))
    u = np.arange(256, dtype=np.uint8).reshape(1, -1)
    for bound in (None, 2.0, 0.75):
        yield _Case(f"B-{bound}", _Joined(bound), u, 0.5, (0.25, 0.125))
    for order in ("a", "ba"):
        yield _Case(
            f"B-{order}",
            _Joined(0.75, order),
            u,
            0.5,
            (0.25,) if order == "a" else (0.25, 0.125),
        )
    yield _Case("B-layout", _Joined(0.75, layout="permute"), u, 0.5, (0.25, 0.125))
    yield _Case("B-split", _Joined(0.75, layout="split"), u, 0.5, (0.25, 0.125))
    yield _Case("B-step", _Joined(0.75, step=0.5), u, 0.5, (0.5, 0.125))
    yield _Case("B-grid", _Joined(0.75, grid=0.25), u, 0.25, (0.25, 0.125))
    i = np.arange(-32768, 32768, dtype=np.int16).reshape(1, -1)
    for lower in (None, -70.0, -70.0625):
        yield _Case(f"B-repeat-{lower}", _Repeated(lower), i, 0.125, (0.125,))
    for lo, hi in ((0.025, 0.03), (-0.03, -0.025), (-0.03, 0.025), (-0.025, 0.03)):
        yield _Case(f"C-{lo}-{hi}", _Tail(lo, hi), u, 0.005, (0.01,))
    yield _Case("C-wide", _Tail(0.025, 0.09), u, 0.005, (0.01,))
    for sign in (-1, 1):
        grid = float(np.nextafter(np.float32(0.005), np.float32(sign)))
        yield _Case(f"C-grid-{sign}", _Tail(0.025, 0.03, grid), u, grid, (0.01,))
    for reshape in (False, True):
        yield _Case(
            f"D-{reshape}",
            _Buffered(reshape),
            (x / 0.125).astype(np.int16),
            0.125,
            (0.125, 0.125),
        )


def _public(model, x, optimize):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "public.circle"
        tico.convert(
            model, (x,), config=tico.CompileConfigV1(circle_optimize=optimize)
        ).save(path)
        document = CircleDocument.load(path)
        document.verify(raise_on_error=True)
        return document


def _endpoint(value, domain, fake):
    # Replay the requested bound encoding using the original PyTorch ops.
    step = domain.scale[0]
    if fake is None:
        code = np.rint(float(np.float32(value)) / step) + domain.zero_point[0]
        limits = np.iinfo(domain.dtype)
        return int(np.clip(code, limits.min, limits.max))
    assert domain.dtype == "int16" and domain.zero_point == [0]
    v = torch.tensor(value, dtype=torch.float32)
    if fake:
        return int(_codes(_fq(v, step), step))
    return int(
        torch.ops.quantized_decomposed.quantize_per_tensor.default(
            v, step, 0, -32768, 32767, torch.int16
        )
    )


def _replay(case, analysis, plan):
    """Replay just the selected scalar Clamp and join paths in these fixtures."""
    x = case.values().numpy()
    values = {}
    targets = torch.ops.aten
    for key, decision in plan.paths.items():
        node, _ = key
        if not decision.inputs:
            # These fixtures have a single external input, optionally annotated
            # directly by a quantizer. Never decode it with the inferred ABI.
            if node.op == "placeholder" or node in analysis.facts.anchors:
                values[key] = x
            continue
        d = decision.domain
        parts = []
        for edge in decision.inputs:
            source = values[edge]
            if edge[0] in decision.convert:
                assert d.dtype == "int16" and d.zero_point == [0]
                source = _generated(source, d.scale[0]).astype(np.float32) * np.float32(
                    d.scale[0]
                )
            parts.append(source)
        v = parts[0]
        if decision.bypass:
            pass
        elif node.target == targets.cat.default:
            v = np.concatenate(parts, axis=node.args[1] if len(node.args) > 1 else 0)
        elif node.target == targets.split_with_sizes.default:
            v = np.split(v, np.cumsum(node.args[1])[:-1], axis=node.args[2])
        elif node.target == operator.getitem:
            v = v[node.args[1]]
        elif node.target == targets.reshape.default:
            v = v.reshape(node.args[1])
        elif node.target == targets.permute.default:
            v = v.transpose(node.args[1])
        elif decision.bounds is not None:
            lo, hi = decision.bounds
            if d is None:
                v = np.clip(v, lo, hi)
            else:
                step = np.float32(d.scale[0])
                zero = d.zero_point[0]
                q = np.rint(v / step) + zero
                if decision.guards:
                    src = plan.paths[decision.inputs[0]].output
                    before = values[decision.inputs[0]]
                    inputs = (
                        before
                        if src is None
                        else (
                            np.rint(before / np.float32(src.scale[0]))
                            + src.zero_point[0]
                        )
                    )
                    for lower, threshold, code in decision.guards:
                        match = inputs <= threshold if lower else inputs >= threshold
                        q = np.where(match, code, q)
                    lo = hi = None
                for lower, bound in ((True, lo), (False, hi)):
                    if bound is not None:
                        code = _endpoint(bound, d, decision.from_fake)
                        q = (np.maximum if lower else np.minimum)(q, code)
                v = (q - zero) * step
        else:
            raise AssertionError(f"Unexpected operator in scalar fixture {node}")
        assert decision.after is None
        values[key] = v
    outputs = next(n for n in analysis.facts.nodes if n.op == "output")
    by_result = {r.dequantize: r for r in analysis.facts.requests}
    results = []
    for out, step in zip(outputs.args[0], case.steps, strict=True):
        if out in by_result:
            q = by_result[out].quantize
            v = values[plan.sources[q]]
            if q not in plan.identities:
                results.append(_generated(v, step))
                continue
        else:
            v = values[out, None]
        results.append(np.rint(v / np.float32(step)).astype(np.int16))
    return results


def _check_codes(case, stage, actual, expected):
    for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
        np.testing.assert_equal(a.shape, e.shape)
        bad = np.flatnonzero(a != e)
        if len(bad):
            i = int(bad[0])
            positions = np.arange(case.inputs.size)
            if isinstance(case.model, _Joined) and case.model.layout == "permute":
                positions = np.tile(positions, 2).reshape(2, -1).T.flatten()
            if isinstance(case.model, _Joined) and case.model.layout == "split":
                positions = np.tile(positions, 2)[128:]
            if isinstance(case.model, _FloatLayout) and case.model.permute:
                positions = positions.reshape(2, -1).T.flatten()
            j = (
                positions[i % case.inputs.size]
                if len(positions) == case.inputs.size
                else positions[i]
            )
            raise AssertionError(
                f"{case.name} {stage} output[{index}][{i}] input={case.inputs.flat[j]} "
                f"value={case.values().numpy().flat[j]} expected={e.flat[i]} "
                f"actual={a.flat[i]} mismatches={len(bad)}"
            )


class BasicTransportNumericsTest(unittest.TestCase):
    def test_plan_and_artifact(self):
        for case in _cases():
            expected = case.expected()
            for opt in (False, True):
                with self.subTest(case=case.name, optimize=opt):
                    planned = []

                    def capture(observations, plan):
                        planned.extend(_replay(case, observations, plan))

                    doc = export_basic(
                        case.model.eval(),
                        (case.values(),),
                        optimize=opt,
                        inspect_plan=capture,
                    )
                    _check_codes(case, "plan", planned, expected)
                    self._artifact(case, doc, expected, planned)

    def _artifact(self, case, doc, expected, planned):
        runtime = CircleReferenceRuntime(doc)
        (source,) = runtime.input_tensors
        if case.grid is None:
            self.assertEqual(source.dtype, np.float32)
            self.assertEqual(tuple(source.shape), case.inputs.shape)
            self.assertIsNone(source.quantization)
        else:
            assert_grid(self, source, case.inputs.shape, case.grid, case.inputs.dtype)
        values = runtime.run(
            [case.values().numpy()], mode=ExecutionMode.FAKE_QUANTIZE
        ).outputs
        codes = []
        for tensor, value, step, ref in zip(
            runtime.output_tensors, values, case.steps, expected, strict=True
        ):
            assert_grid(self, tensor, ref.shape, step)
            codes.append(np.rint(value / np.float32(step)).astype(np.int16))
        _check_codes(case, "Circle", codes, expected)
        if planned is not None:
            _check_codes(case, "Circle vs plan", codes, planned)
        self._verify_integer_parts(case, doc, runtime, basic=planned is not None)
        for value, step, ref in zip(values, case.steps, expected, strict=True):
            np.testing.assert_array_equal(
                value, ref.astype(np.float32) * np.float32(step)
            )

    def test_public_export(self):
        for case in _cases():
            expected = case.expected()
            for opt in (False, True):
                with self.subTest(case=case.name, optimize=opt):
                    doc = _public(case.model.eval(), case.values(), opt)
                    self._artifact(case, doc, expected, None)

    def _verify_integer_parts(self, case, doc, runtime, *, basic):
        # MINIMUM/MAXIMUM and quantized comparisons do not have a NATIVE
        # backend. Inspect their stored constants and execute the actual
        # conversions in isolation, with values from the declared input ABI.
        program = runtime.program
        payloads = []
        for op in program.operators:
            if op.name in ("MINIMUM", "MAXIMUM", "SELECT_V2"):
                literal = program.tensor(op.inputs[1])
                assert literal.constant is not None
                self.assertEqual(
                    literal.quantization, program.tensor(op.outputs[0]).quantization
                )
                payloads.append(int(literal.constant.item()))
            if op.name != "QUANTIZE":
                continue
            src = program.tensor(op.inputs[0])
            dest = program.tensor(op.outputs[0])
            steps = {float(np.float32(s)): s for s in case.steps}
            self.assertIn(dest.quantization.scale[0], steps)
            target = steps[dest.quantization.scale[0]]
            assert_grid(self, dest, tuple(src.shape), target)
            values = case.values().numpy()
            if isinstance(case.model, _FloatLayout):
                values = values.reshape(2, -1)
                if case.model.permute:
                    values = values.T
                # A conversion may commute with a layout in O1.
                if tuple(src.shape) == case.inputs.shape:
                    values = case.inputs
                elif tuple(src.shape) != values.shape:
                    values = case.inputs.reshape(src.shape)
                data = values
            elif isinstance(case.model, _Joined) and not basic:
                # Shared execution can quantize after a U8 join or Clamp.
                # Supply the full input lattice to each extracted conversion.
                assert_grid(self, src, tuple(src.shape), case.grid, np.uint8)
                data = np.resize(case.inputs, src.shape)
                values = (data.astype(np.float32) - 128) * np.float32(case.grid)
            else:
                self.assertEqual(op.inputs[0], program.inputs[0])
                data = case.inputs
            prefix = extract_by_operator_indices(doc, [op.index]).document
            (actual,) = (
                CircleReferenceRuntime(prefix)
                .run([data], mode=ExecutionMode.NATIVE)
                .outputs
            )
            np.testing.assert_array_equal(actual, _generated(values, target))
        if isinstance(case.model, _Joined) and basic:
            for index, step in enumerate(case.steps):
                last = case.model.bound if not index else None
                for limit in (0.625, 1.0):
                    if last is not None:
                        limit = min(limit, last)
                    endpoints = torch.tensor([-limit, limit])
                    for code in _codes(_fq(endpoints, step), step):
                        self.assertIn(code, payloads)
        if isinstance(case.model, _Repeated):
            self.assertTrue({-5, 5, 4}.issubset(payloads))
        if isinstance(case.model, _Buffered):
            self.assertEqual(set(payloads), {-5, 5})
        if isinstance(case.model, _FloatLayout):
            bounds = torch.tensor([case.model.lo, case.model.hi])
            self.assertCountEqual(
                payloads, _codes(_fq(bounds, case.steps[0]), case.steps[0]).tolist()
            )
            native = runtime.run([case.inputs], mode=ExecutionMode.NATIVE).outputs
            _check_codes(case, "NATIVE", native, case.expected())
        if isinstance(case.model, _Tail):
            bounds = torch.tensor([case.model.lo, case.model.hi])
            expected = _codes(_fq(bounds, case.steps[0]), case.steps[0])
            self.assertCountEqual(payloads, expected.tolist())
            for op in program.operators:
                if op.name not in ("LESS_EQUAL", "GREATER_EQUAL"):
                    continue
                threshold = program.tensor(op.inputs[1])
                self.assertEqual(
                    threshold.quantization, runtime.input_tensors[0].quantization
                )
                value = threshold.constant.item()
                x = case.values().numpy()
                if op.name == "LESS_EQUAL":
                    np.testing.assert_array_equal(
                        case.inputs <= value, x <= np.float32(case.model.lo)
                    )
                else:
                    np.testing.assert_array_equal(
                        case.inputs >= value, x >= np.float32(case.model.hi)
                    )

    def test_conflicting_grids_and_reachable_raw_bound(self):
        x = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
        with self.assertRaisesRegex(NotYetSupportedError, "Ambiguous transport source"):
            _public(_Buffered(True, 0.25).eval(), x, False)
        with self.assertRaisesRegex(NotYetSupportedError, "Ambiguous transport source"):
            export_basic(_Buffered(True, 0.25).eval(), (x,))
        with self.assertRaisesRegex(NotYetSupportedError, "raw values"):
            export_basic(_Repeated(-0.5625).eval(), (x,))

    def test_bad_planned_endpoint_is_detected(self):
        case = next(_cases())

        def corrupt(observations, plan):
            paths = dict(plan.paths)
            key = next(k for k, d in paths.items() if d.bounds is not None)
            lo, hi = paths[key].guards
            paths[key] = replace(paths[key], guards=(lo._replace(code=-3), hi))
            bad = _replay(case, observations, replace(plan, paths=paths))
            with self.assertRaisesRegex(AssertionError, "expected=-2 actual=-3"):
                _check_codes(case, "injected endpoint", bad, case.expected())

        export_basic(case.model.eval(), (case.values(),), inspect_plan=corrupt)

    def test_explicit_boundary_resets_clipping_history(self):
        class Reset(torch.nn.Module):
            def forward(self, x):
                a = _u8(x, 0.5).clamp(-0.625, 0.625)
                b = _qdq(a, 0.125)
                return _fq(b.clamp(-1.0, 1.0), 0.25), _fq(a, 0.25)

        codes = np.arange(256, dtype=np.uint8).reshape(1, -1)
        x = torch.from_numpy((codes.astype(np.float32) - 128) * 0.5)
        model = Reset().eval()
        # The explicit Q/DQ commits +/-5. The next generated conversion
        # sees an interior tie, while the direct sibling sees an FQ endpoint.
        saved = _qdq(x.clamp(-0.625, 0.625), 0.125)
        after = _generated(saved.numpy(), 0.25)
        direct = _codes(model(x)[1], 0.25)
        self.assertEqual((int(after.max()), int(direct.max())), (3, 2))
        for basic in (True, False):
            for opt in (False, True):
                with self.subTest(basic=basic, optimize=opt):
                    doc = (
                        export_basic(model, (x,), optimize=opt)
                        if basic
                        else _public(model, x, opt)
                    )
                    rt = CircleReferenceRuntime(doc)
                    assert_grid(self, rt.input_tensors[0], codes.shape, 0.5, np.uint8)
                    actual = rt.run(
                        [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    for tensor, out, expected in zip(
                        rt.output_tensors, actual, (after, direct), strict=True
                    ):
                        assert_grid(self, tensor, codes.shape, 0.25)
                        np.testing.assert_array_equal(
                            out, expected.astype(np.float32) * 0.25
                        )
                    (op,) = [
                        op
                        for op in rt.program.operators
                        if op.name == "QUANTIZE"
                        and op.inputs[0] not in rt.program.inputs
                    ]
                    prefix = extract_by_operator_indices(doc, [op.index]).document
                    (result,) = (
                        CircleReferenceRuntime(prefix)
                        .run([_codes(saved, 0.125)], mode=ExecutionMode.NATIVE)
                        .outputs
                    )
                    np.testing.assert_array_equal(result, after)

    def test_full_int16_sequential_saturation_and_standalone_narrow(self):
        class Sequential(torch.nn.Module):
            def forward(self, x):
                full = _fq(x, 0.125)
                limited = _qdq(full, 0.0625)
                narrow = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    full, 0.125, 0, -32767, 32767, torch.int16
                )
                return _fq(limited.reshape(256, 256), 0.25), narrow

        inputs = np.arange(-32768, 32768, dtype=np.int16).reshape(1, -1)
        x = torch.from_numpy(inputs.astype(np.float32) * 0.125)
        model = Sequential().eval()
        narrow = model(x)[1].numpy()
        # The first requantization saturates before the second one rounds.
        limited = _qdq(x, 0.0625)
        expected = _generated(limited.numpy().reshape(256, 256), 0.25)
        self.assertFalse(
            np.array_equal(expected, _generated(x.numpy().reshape(256, 256), 0.25))
        )
        np.testing.assert_array_equal(narrow, np.maximum(inputs, -32767))
        for basic in (True, False):
            for opt in (False, True):
                with self.subTest(basic=basic, optimize=opt):
                    doc = (
                        export_basic(model, (x,), optimize=opt)
                        if basic
                        else _public(model, x, opt)
                    )
                    rt = CircleReferenceRuntime(doc)
                    assert_grid(self, rt.input_tensors[0], inputs.shape, 0.125)
                    assert_grid(self, rt.output_tensors[0], expected.shape, 0.25)
                    assert_grid(self, rt.output_tensors[1], inputs.shape, 0.125)
                    real, clipped = rt.run(
                        [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    np.testing.assert_array_equal(
                        real, expected.astype(np.float32) * 0.25
                    )
                    np.testing.assert_array_equal(
                        clipped, narrow.astype(np.float32) * 0.125
                    )
                    sub = extract_by_tensor_indices(
                        doc, to_tensors=rt.program.outputs[:1]
                    ).document
                    (codes,) = (
                        CircleReferenceRuntime(sub)
                        .run([inputs], mode=ExecutionMode.NATIVE)
                        .outputs
                    )
                    np.testing.assert_array_equal(codes, expected)
                    (op,) = [op for op in rt.program.operators if op.name == "MAXIMUM"]
                    bound = rt.program.tensor(op.inputs[1]).constant
                    assert bound is not None
                    self.assertEqual(bound.item(), -32767)
