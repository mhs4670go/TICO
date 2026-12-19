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

"""Read original storage anchors and executable quantizers before any FX edits."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch.export import ExportedProgram
from torch.fx import Node

from tico.passes import ops
from tico.passes.decompose_fake_quantize import FROM_FAKE_QUANTIZE
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.quantization.passes.transport_domains import (
    constant_tensors,
    is_transport,
    transport_inputs,
    validate_quantize,
)
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import (
    assert_supported_mx_export_options,
    is_mx_dtype,
    mx_dtype_from_elem_format,
    normalize_mx_axis,
    normalize_mx_elem_format,
)
from tico.utils.utils import get_quant_dtype
from tico.utils.validate_args_kwargs import (
    DequantizePerTensorArgs,
    QuantizePerTensorArgs,
)


def _schema(node: torch.fx.Node) -> str:
    return getattr(getattr(node.target, "_schema", None), "name", "")


def _unresolved_quantization_boundary(node: torch.fx.Node) -> bool:
    """Missing metadata never authorizes inference across an explicit boundary.

    Weight DQ domains become authoritative only after RemoveWeightDequantOp
    can materialize their constant carriers. Preserve consumer quantizers until
    that domain is known, including during standalone resolver calls.
    """
    name = _schema(node)
    return QPARAM_KEY not in node.meta and name.startswith(
        (
            "quantized_decomposed::quantize",
            "quantized_decomposed::dequantize",
            "circle_custom::quantize",
            "circle_custom::dequantize",
        )
    )


def _arg(node: torch.fx.Node, index: int):
    if index < len(node.args):
        return node.args[index]
    argument = getattr(node.target, "_schema").arguments[index]
    return node.kwargs.get(argument.name, argument.default_value)


def _mx_options(node: torch.fx.Node) -> tuple[str, int, str, str]:
    source = _arg(node, 0)
    assert isinstance(source, torch.fx.Node)
    if _schema(node) == "circle_custom::dequantize_mx":
        source = _arg(source, 0)
        assert isinstance(source, torch.fx.Node)
    element, raw_axis = _arg(node, 1), _arg(node, 2)
    assert isinstance(element, str) and isinstance(raw_axis, int)
    elem_format = normalize_mx_elem_format(element)
    axis = normalize_mx_axis(raw_axis, source.meta["val"].ndim)
    method, rounding = _arg(node, 3), _arg(node, 4)
    assert isinstance(method, str) and isinstance(rounding, str)
    assert_supported_mx_export_options(
        elem_format=elem_format, shared_exp_method=method, round=rounding
    )
    return elem_format, axis, method, rounding


def _from_fake_quantize(quantize: torch.fx.Node) -> bool:
    return quantize.meta.get("custom", {}).get(FROM_FAKE_QUANTIZE, False)


@dataclass(frozen=True)
class QuantizationRequest:
    """One marker destination and executable effect, not a storage assignment."""

    quantize: torch.fx.Node
    dequantize: torch.fx.Node | None
    source: torch.fx.Node
    domain: QuantParam
    effect: tuple
    preserve_clipping: bool
    from_fake_quantize: bool


def _requests(graph: torch.fx.Graph) -> list[QuantizationRequest]:
    result = []
    effect: tuple
    for dq in graph.nodes:
        schema = _schema(dq)
        if (
            schema == "quantized_decomposed::dequantize_per_tensor"
            and dq.target
            == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        ):
            q = _arg(dq, 0)
            assert isinstance(q, torch.fx.Node)
            if q.target != torch.ops.quantized_decomposed.quantize_per_tensor.default:
                continue
            qa = QuantizePerTensorArgs(*[_arg(q, i) for i in range(6)])
            if dq.kwargs.get("out_dtype") is not None:
                raise NotYetSupportedError(
                    f"Quantization request {dq.name}: explicit Dequantize out_dtype is unsupported; it cannot be discarded during folding."
                )
            da = DequantizePerTensorArgs(*[_arg(dq, i) for i in range(6)])
            if (qa.scale, qa.zero_p, qa.dtype, qa.quant_min, qa.quant_max) != (
                da.scale,
                da.zero_point,
                da.dtype,
                da.quant_min,
                da.quant_max,
            ):
                continue
            domain = QuantParam(
                dtype=get_quant_dtype(qa.quant_min, qa.quant_max),
                scale=[qa.scale],
                zero_point=[qa.zero_p],
            )
            effect = (qa.quant_min, qa.quant_max, qa.dtype)
            preserve = bool(q.meta.get("_preserve_affine_clipping")) or (
                domain.dtype == "int16" and qa.quant_min == -32767
            )
        elif schema == "circle_custom::dequantize_mx":
            q = _arg(dq, 0)
            assert isinstance(q, torch.fx.Node)
            if _schema(q) != "circle_custom::quantize_mx" or _mx_options(
                q
            ) != _mx_options(dq):
                continue
            options = _mx_options(q)
            domain = QuantParam(
                dtype=mx_dtype_from_elem_format(options[0]),
                quantized_dimension=options[1],
            )
            effect, preserve = options, False
        else:
            continue
        source = _arg(q, 0)
        assert isinstance(source, torch.fx.Node)
        result.append(
            QuantizationRequest(
                q, dq, source, domain, effect, preserve, _from_fake_quantize(q)
            )
        )
    return result


@dataclass(frozen=True)
class TransportAnalysis:
    nodes: tuple[Node, ...]
    anchors: dict[Node, QuantParam]
    requests: tuple[QuantizationRequest, ...]
    standalone: tuple[QuantizationRequest, ...]
    clipping: frozenset[Node]
    floating: frozenset[Node]
    constants: dict[Node, torch.Tensor]


def analyze_transport(ep: ExportedProgram) -> TransportAnalysis:
    """Collect facts in a side table. Constant entries borrow the original payload."""
    nodes = tuple(ep.graph.nodes)
    constants = constant_tensors(ep)
    floating = {node for node, value in constants.items() if value.is_floating_point()}
    anchors = {
        node: copy.deepcopy(node.meta[QPARAM_KEY])
        for node in nodes
        if QPARAM_KEY in node.meta
    }
    requests = tuple(_requests(ep.graph))
    markers = {r.quantize for r in requests}
    clipping = set()
    standalone = []
    for node in nodes:
        if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default:
            args = QuantizePerTensorArgs(*[_arg(node, i) for i in range(6)])
            domain = anchors.setdefault(
                node,
                QuantParam(
                    dtype=get_quant_dtype(args.quant_min, args.quant_max),
                    scale=[args.scale],
                    zero_point=[args.zero_p],
                ),
            )
            if node.meta.get("_preserve_affine_clipping") or (
                args.quant_min == -32767 and args.quant_max == 32767
            ):
                clipping.add(node)
            validate_quantize(
                node, destination=domain, preserve_clipping=node in clipping
            )
            if node not in markers:
                standalone.append(
                    QuantizationRequest(
                        node,
                        None,
                        _arg(node, 0),
                        domain,
                        (args.quant_min, args.quant_max, args.dtype),
                        node in clipping,
                        _from_fake_quantize(node),
                    )
                )
        elif _schema(node) == "circle_custom::quantize_mx":
            options = _mx_options(node)
            anchors.setdefault(
                node,
                QuantParam(
                    dtype=mx_dtype_from_elem_format(options[0]),
                    quantized_dimension=options[1],
                ),
            )
        if node in anchors and is_mx_dtype(anchors[node].dtype):
            domain = anchors[node]
            if _schema(node) in {
                "circle_custom::quantize_mx",
                "circle_custom::dequantize_mx",
            }:
                domain.quantized_dimension = _mx_options(node)[1]
            else:
                domain.quantized_dimension = normalize_mx_axis(
                    domain.quantized_dimension, node.meta["val"].ndim
                )

    for request in requests:
        dq, source, domain = request.dequantize, request.source, request.domain
        assert dq is not None
        anchors[request.quantize] = domain
        if dq.meta.get(EXPLICIT_EMBEDDING):
            continue
        anchors[dq] = domain
        if (
            not is_transport(source)
            and (source.target not in ops.aten.clamp or is_mx_dtype(domain.dtype))
            and not source.meta.get(FLOAT_EMBEDDING)
            and not _unresolved_quantization_boundary(source)
            and (source not in floating or is_mx_dtype(domain.dtype))
        ):
            # Direct producer requests outrank any backward transport proposal.
            anchors.setdefault(source, domain)
    floating.difference_update(anchors)
    for node in nodes:
        if (
            is_transport(node)
            and node not in anchors
            and all(source in floating for source in transport_inputs(node))
        ):
            floating.add(node)
    return TransportAnalysis(
        nodes,
        anchors,
        requests,
        tuple(standalone),
        frozenset(clipping),
        frozenset(floating),
        constants,
    )
