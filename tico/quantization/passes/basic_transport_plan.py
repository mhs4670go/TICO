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

"""Read-only per-consumer decisions for ResolveTransportDomains.

Paths refer to original FX nodes. None denotes the original raw value, a
consumer identifies a private path to its Quantize or composed Clamp.
No weights, replacement nodes or mutable graph state belong to a plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.export import ExportedProgram
from torch.fx import Node

from tico.passes import ops
from tico.quantization.passes.legalize_quantized_clamp import (
    clamp_guards,
    clamp_observers,
    ClampGuard,
)
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.quantization.passes.propagate_qparam_forward import arithmetic_fallback
from tico.quantization.passes.transport_analysis import (
    _arg,
    _unresolved_quantization_boundary,
    QuantizationRequest,
    TransportAnalysis,
)
from tico.quantization.passes.transport_domains import (
    can_represent_domain,
    can_represent_literal,
    exact_step_ratio,
    is_transport,
    map_transport_domain,
    same_domain,
    TensorDomain,
    transport_inputs,
    validate_quantize,
)
from tico.serialize.quant_param import QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import is_mx_dtype
from tico.utils.utils import quant_min_max

_CAT = torch.ops.aten.cat.default
_SPLIT = torch.ops.aten.split_with_sizes.default
_Path = tuple[Node, Node | None]
_Bounds = tuple[float | None, float | None]
_Range = tuple[float, float]
_Grids = dict[TensorDomain, QuantParam]


@dataclass(frozen=True)
class PathAnalysis:
    facts: TransportAnalysis
    observers: dict[Node, QuantizationRequest]
    inputs: dict[Node, tuple[Node, ...]]
    raw: dict[Node, tuple[Node, ...]]
    demands: dict[Node, tuple[Node, ...]]
    candidates: dict[Node, _Grids]
    ranges: dict[Node, _Range]
    bounds: dict[Node, _Bounds]
    composed: dict[Node, Node]
    # For a private observation of a joined value, apply the final scalar
    # bounds on the individual operands. None means the join now suffices.
    distributed: dict[_Path, _Bounds | None]

    def limits(self, path: _Path) -> _Bounds | None:
        return self.distributed.get(path, self.bounds.get(path[0]))

    def bypass(self, path: _Path) -> bool:
        node, observer = path
        return (path in self.distributed and self.distributed[path] is None) or (
            observer is not None and self.composed.get(observer) is node
        )


def _extent(domain: QuantParam) -> _Range | None:
    if (
        domain.dtype not in ("uint8", "int16", "uint4")
        or domain.quantized_dimension is not None
    ):
        return None
    assert domain.scale and domain.zero_point
    ends = torch.tensor(quant_min_max(domain.dtype), dtype=torch.float32)
    lo, hi = ((ends - domain.zero_point[0]) * domain.scale[0]).tolist()
    return lo, hi


def _clip(value: float, limits: _Bounds) -> float:
    low, high = limits
    return min(
        max(value, -math.inf if low is None else low),
        math.inf if high is None else high,
    )


def _compose(first: _Bounds, second: _Bounds) -> _Bounds:
    # Clamp is monotone. Clipping both endpoints also handles disjoint intervals.
    low, high = first
    return (
        second[0] if low is None else _clip(low, second),
        second[1] if high is None else _clip(high, second),
    )


def analyze_paths(ep: ExportedProgram, facts: TransportAnalysis) -> PathAnalysis:
    """Inventory raw edges and executable observers separately from grid votes."""
    observers = {r.quantize: r for r in (*facts.requests, *facts.standalone)}
    inputs: dict[Node, tuple[Node, ...]] = {}
    bounds: dict[Node, _Bounds] = {}
    ranges: dict[Node, _Range] = {}
    composed: dict[Node, Node] = {}
    joined: dict[Node, tuple[Node, ...]] = {}
    distributed: dict[_Path, _Bounds | None] = {}
    # Only a scalar Clamp followed by value-preserving layout can supply
    # an endpoint proof here. A lossy concat or Q/DQ ends this chain.
    clipped: dict[Node, Node] = {}
    for node in facts.nodes:
        if node in facts.anchors:
            # Explicit Q/DQ starts a fresh proof, even on the very same grid.
            extent = _extent(facts.anchors[node])
            if extent is not None:
                ranges[node] = extent
        elif node in facts.constants and any(
            user.target == _CAT for user in node.users
        ):
            value = facts.constants[node]
            if value.is_floating_point() and value.numel():
                lo, hi = torch.aminmax(value.detach())
                ranges[node] = float(lo), float(hi)
        if node.target in ops.aten.clamp and node not in facts.anchors:
            source = _arg(node, 0)
            low, high = _arg(node, 1), _arg(node, 2)
            if all(
                v is None or isinstance(v, (int, float)) and math.isfinite(v)
                for v in (low, high)
            ) and (low is None or high is None or low <= high):
                limits = (low, high)
                if source in clipped:
                    # Only this consumer bypasses the earlier Clamp. Its private
                    # layout carries the original input up to the composed bounds.
                    inner = clipped[source]
                    composed[node] = inner
                    limits = _compose(bounds[inner], limits)
                bounds[node] = limits
                clipped[node] = node
                if source in ranges:
                    left, right = ranges[source]
                    ranges[node] = _clip(left, limits), _clip(right, limits)
            inputs[node] = (source,)
        elif is_transport(node) or node.target == _SPLIT:
            # Keep the actual tuple edge for copying split paths.
            data = (
                tuple(transport_inputs(node))
                if node.target == _CAT
                else (_arg(node, 0),)
            )
            inputs[node] = data
            if (
                node not in facts.anchors
                and node.target not in (_CAT, torch.ops.aten.constant_pad_nd.default)
                and data[0] in clipped
            ):
                clipped[node] = clipped[data[0]]
            if node not in facts.anchors:
                if node.target == _CAT and all(src in clipped for src in data):
                    # Distribute only across a copy. Do not cross an explicit
                    # quantizer, a mixed-grid fallback, padding or an MX edge.
                    leaves = tuple(dict.fromkeys(clipped[src] for src in data))
                    origins = [facts.anchors.get(inputs[n][0]) for n in leaves]
                    if all(
                        d is not None
                        and d.dtype in ("uint8", "int16")
                        and d.quantized_dimension is None
                        and origins[0] is not None
                        and same_domain(d, origins[0])
                        for d in origins
                    ):
                        joined[node] = leaves
                elif (
                    node.target not in (_CAT, torch.ops.aten.constant_pad_nd.default)
                    and data[0] in joined
                ):
                    joined[node] = joined[data[0]]
            if node not in facts.anchors and all(src in ranges for src in data):
                left = min(ranges[src][0] for src in data)
                right = max(ranges[src][1] for src in data)
                if node.target == torch.ops.aten.constant_pad_nd.default:
                    left, right = min(0, left), max(0, right)
                ranges[node] = left, right

    raw: dict[Node, list[Node]] = {}
    demands: dict[Node, dict[Node, None]] = {}
    candidates: dict[Node, _Grids] = {}
    for node in reversed(facts.nodes):
        if node in observers:
            request = observers[node]
            if is_mx_dtype(request.domain.dtype):
                # A layout before an MX marker must retain its original input.
                raw.setdefault(request.source, []).append(node)
            else:
                demands.setdefault(request.source, {})[node] = None
            continue
        if node not in inputs:
            for src in node.all_input_nodes:
                raw.setdefault(src, []).append(node)
            continue
        if node not in raw and node not in demands and node not in facts.anchors:
            continue
        through = node not in facts.anchors and node.target not in ops.aten.clamp
        for src in inputs[node]:
            if (
                node in bounds
                and src in joined
                and node not in raw
                and all(
                    q in observers and observers[q].source is node
                    for q in demands.get(node, ())
                )
            ):
                # This consumer sees one original quantizer after the join.
                # Compose its bounds before that rounding, independently on
                # each operand. Other users of the join retain their own paths.
                for q in demands.get(node, ()):
                    distributed[node, q] = None
                    for inner in joined[src]:
                        distributed[inner, q] = _compose(bounds[inner], bounds[node])
                    demands.setdefault(src, {})[q] = None
            elif node in composed:
                demands.setdefault(src, {})[node] = None
            else:
                if node in raw or not through:
                    raw.setdefault(src, []).append(node)
                if through:
                    demands.setdefault(src, {}).update(demands.get(node, {}))
    for node, users in demands.items():
        for q in users:
            if q in composed:
                continue
            request = observers[q]
            if request.dequantize is not None or node in inputs:
                candidates.setdefault(node, {})[
                    TensorDomain.from_qparam(request.domain)
                ] = request.domain
    # A Clamp consumer's grid can also be storage for upstream mixed
    # operands, but only if each operand independently proves an exact copy.
    # Never push the quantizer effect or an input ABI through arithmetic.
    for node in reversed(facts.nodes):
        if node in candidates and node in inputs and node not in facts.anchors:
            for src in inputs[node]:
                if src in inputs and src not in facts.anchors:
                    candidates.setdefault(src, {}).update(candidates[node])
    # As in LegalizeQuantizedClamp, infer a missing input ABI from Q/DQ
    # markers only. A standalone Q can observe a float Clamp without owning it.
    for node in inputs:
        if node.target not in ops.aten.clamp:
            continue
        src = inputs[node][0]
        if src.op == "placeholder" and src.name in ep.graph_signature.user_inputs:
            for q in demands.get(node, {}):
                if q in composed:
                    continue
                if observers[q].dequantize is not None:
                    domain = observers[q].domain
                    candidates.setdefault(src, {})[
                        TensorDomain.from_qparam(domain)
                    ] = domain

    return PathAnalysis(
        facts,
        observers,
        inputs,
        {n: tuple(users) for n, users in raw.items()},
        {n: tuple(users) for n, users in demands.items() if users},
        candidates,
        ranges,
        bounds,
        composed,
        distributed,
    )


@dataclass(frozen=True)
class Decision:
    domain: QuantParam | None
    inputs: tuple[_Path, ...] = ()
    convert: tuple[Node, ...] = ()
    from_fake: bool | None = None
    bounds: _Bounds | None = None
    after: QuantParam | None = None
    bypass: bool = False
    guards: tuple[ClampGuard, ...] = ()

    @property
    def output(self) -> QuantParam | None:
        return self.after or self.domain


@dataclass(frozen=True)
class BasicPlan:
    paths: dict[_Path, Decision]
    sources: dict[Node, _Path]
    # Q/DQ identities which are proven removable after the planned rewiring.
    identities: frozenset[Node]


def _grid_key(domain):
    return domain.dtype, domain.scale, domain.zero_point


def _fits(source, target, extent):
    if can_represent_domain(source, target):
        return True
    span = _extent(target)
    return (
        extent is not None
        and span is not None
        and _extent(source) is not None
        and span[0] <= extent[0] <= extent[1] <= span[1]
        and exact_step_ratio(source.scale[0], target.scale[0]) is not None
    )


def _concat(node, observer, edges, analysis, domains, exact, ranges):
    """Decide storage using operands only. No consumer arithmetic is inspected."""
    known = [domain for domain in domains if domain is not None]
    desired = analysis.facts.anchors.get(node)
    if not known and desired is None:
        return None, {}
    uniform = len(known) == len(edges) and all(same_domain(known[0], d) for d in known)
    if uniform:
        actual = map_transport_domain(known[0], node)
        if desired is not None and same_domain(actual, desired):
            actual = desired
        # Retain only alternative grids proven separately for every operand.
        common = {
            grid: candidate
            for edge in edges
            for grid, candidate in exact.get(edge, {}).items()
            if all(
                grid in exact.get(other, {}) or _fits(src, candidate, ranges.get(other))
                for other, src in zip(edges, domains)
            )
        }
        return actual, common
    if any(
        d.quantized_dimension is not None or d.dtype not in ("uint4", "uint8", "int16")
        for d in known
    ):
        raise NotYetSupportedError(
            f"Unsupported distinct-domain concat {node.name}: {known}"
        )
    if observer is not None:
        # A private path is free to round each operand directly to its observer.
        return analysis.observers[observer].domain, {}
    candidates = dict(analysis.candidates.get(node, {}))
    for edge in edges:
        candidates.update(exact.get(edge, {}))
    fallback = None
    if known and (
        all(same_domain(known[0], d) for d in known)
        or all(d.dtype == "int16" for d in known)
    ):
        fallback = max(known, key=lambda d: d.scale[0])
        candidates[TensorDomain.from_qparam(fallback)] = fallback
    if desired is not None:
        candidates[TensorDomain.from_qparam(desired)] = desired
    valid = {}
    for grid, domain in candidates.items():
        if all(
            (
                (grid in exact.get(edge, {}) or _fits(src, domain, ranges.get(edge)))
                if src is not None
                else (
                    edge[0] in analysis.facts.constants
                    and can_represent_literal(analysis.facts.constants[edge[0]], domain)
                )
            )
            for edge, src in zip(edges, domains)
        ):
            valid[grid] = domain
    if desired is not None:
        return desired, valid
    if fallback and (
        TensorDomain.from_qparam(fallback) in valid
        or not valid
        and all(
            d is not None or e[0].meta.get(FLOAT_EMBEDDING)
            for e, d in zip(edges, domains)
        )
    ):
        # The established mixed INT16 raw ABI may itself be lossy.
        return fallback, valid
    if valid:
        return min(valid.values(), key=_grid_key), valid
    raise NotYetSupportedError(
        f"Concat {node.name} has no safe domain for raw values at {analysis.raw.get(node)}: "
        f"operands={domains}, candidates={list(candidates)} require exact grids and ranges."
    )


def _clamp(ep, analysis, node, observer, source, exact, extent):
    request = analysis.observers[observer] if observer is not None else None
    if source is None:
        # A floating layout need not change the input ABI. Convert on the
        # private edge so the original observer still encodes the bounds.
        if (
            request is not None
            and request.dequantize is not None
            and request.domain.dtype in ("uint8", "int16")
            and request.domain.quantized_dimension is None
            and node in analysis.bounds
        ):
            return request.domain, request.from_fake_quantize
        return None, None
    if is_mx_dtype(source.dtype):
        if node in analysis.raw:
            raise NotYetSupportedError(
                f"Clamp {node.name} cannot assign an affine grid to a raw MX user."
            )
        if len(analysis.demands.get(node, ())) > 1:
            raise NotYetSupportedError(
                f"Clamp {node.name} cannot share multiple affine requests on an MX input."
            )
        if (
            request is None
            or request.source is not node
            or request.dequantize is None
            or len(analysis.demands[node]) != 1
            or request.domain.dtype not in ("uint8", "int16")
        ):
            raise NotYetSupportedError(
                f"Clamp {node.name} on MXINT8 requires a direct affine output marker."
            )
        return request.domain, request.from_fake_quantize
    options = []
    if request is not None:
        options.append((request.domain, request.from_fake_quantize))
    options.append((source, None))
    alternatives = dict(exact)
    if request is None:
        alternatives.update(analysis.candidates.get(node, {}))
    options.extend((d, None) for d in sorted(alternatives.values(), key=_grid_key))
    for execution, fake in options:
        if _preserves(
            ep, analysis, node, request, source, exact, extent, execution, fake
        ):
            return execution, fake
    raise NotYetSupportedError(
        f"Clamp {node.name} from {analysis.inputs[node][0]} ({source}) cannot preserve "
        f"{'raw values' if observer is None else 'codes'} at {observer or analysis.raw.get(node)} "
        f"in {options}: interior or endpoint is not representable."
    )


def _preserves(ep, analysis, node, request, source, exact, extent, execution, fake):
    """Check one proposed execution against one original observation."""
    if execution is None:
        return source is None
    routes = {}
    if request is not None:
        route = TensorDomain.from_qparam(request.domain), request.from_fake_quantize
        routes[route] = request.domain
    if fake is not None and (TensorDomain.from_qparam(execution), fake) not in routes:
        return False
    lattice = exact.get(TensorDomain.from_qparam(execution), source)
    result = clamp_observers(
        ep,
        node,
        lattice,
        execution,
        routes,
        from_fake=fake,
        reachable=extent,
        bounds=analysis.limits((node, request.quantize if request else None)),
    )
    return result is not None and (result[0] if request is None else route in result[1])


def _ordinary(node, analysis, paths):
    domain = analysis.facts.anchors.get(node)
    if (
        domain is not None
        or node.meta.get(FLOAT_EMBEDDING)
        or node in analysis.facts.floating
        or _unresolved_quantization_boundary(node)
    ):
        return domain
    if node.op == "call_function" and node.all_input_nodes:
        source = node.all_input_nodes[0]
        domain = arithmetic_fallback(node, source, paths[source, None].output)
        if domain is not None:
            return domain
    candidates = analysis.candidates.get(node, {})
    if len(candidates) > 1:
        raise NotYetSupportedError(
            f"Ambiguous transport source {node.name}: incompatible unanchored requests "
            f"{list(candidates)} at {analysis.demands.get(node, tuple(node.users))}."
        )
    return next(iter(candidates.values()), None)


def _edge(node, observer, analysis):
    if (
        node in analysis.inputs
        and node not in analysis.facts.anchors
        and observer in analysis.demands.get(node, ())
    ):
        return node, observer
    return node, None


def _input_paths(node, observer, analysis):
    if node.target in ops.aten.clamp and (node, observer) not in analysis.distributed:
        observer = node if node in analysis.composed else None
    return tuple(_edge(src, observer, analysis) for src in analysis.inputs[node])


def _paths(node, analysis):
    if node not in analysis.inputs or node in analysis.facts.anchors:
        yield None
        return
    if node in analysis.raw:
        yield None
    yield from analysis.demands.get(node, ())


def _record_storage(path, decision, exact, ranges):
    node, _ = path
    edges = decision.inputs
    first = edges[0]
    clamp = node.target in ops.aten.clamp and not decision.bypass
    # Retain tighter ranges only across proven lossless copies. A
    # requantizer (including ordinary lossy INT16 concat) resets them.
    if decision.after is not None:
        exact.pop(path, None)
    if decision.output is None:
        return
    extent = _extent(decision.output)
    if extent is None:
        return
    if (
        clamp
        and decision.after is None
        and path[1] is None
        and decision.bounds is not None
        and first in ranges
    ):
        # A successful raw Clamp proof preserves the actual clipped range.
        # Do not widen a repeated operand back to the full storage dtype.
        lo, hi = ranges[first]
        extent = _clip(lo, decision.bounds), _clip(hi, decision.bounds)
    if decision.after is None and not clamp and (not decision.convert or path in exact):
        if node.target != _CAT:
            exact[path] = exact.get(first, {})
        if all(edge in ranges for edge in edges):
            left = min(ranges[edge][0] for edge in edges)
            right = max(ranges[edge][1] for edge in edges)
            if node.target == torch.ops.aten.constant_pad_nd.default:
                left, right = min(0, left), max(0, right)
            extent = left, right
    ranges[path] = extent


def _identity(request: QuantizationRequest, actual: QuantParam | None) -> bool:
    return (
        request.dequantize is not None
        and not request.dequantize.meta.get(EXPLICIT_EMBEDDING)
        and not request.preserve_clipping
        and actual is not None
        and same_domain(actual, request.domain)
    )


def plan_paths(ep: ExportedProgram, analysis: PathAnalysis) -> BasicPlan:
    """Resolve original dependencies in topological order without mutating FX."""
    paths: dict[_Path, Decision] = {}
    exact: dict[_Path, _Grids] = {}
    ranges: dict[_Path, _Range] = {}
    for node in analysis.facts.nodes:
        for observer in _paths(node, analysis):
            path = node, observer
            if node not in analysis.inputs:
                domain = _ordinary(node, analysis, paths)
                paths[path] = Decision(domain)
                if domain is not None:
                    span = _extent(domain)
                    if span is not None:
                        ranges[path] = span
                elif node in analysis.ranges:
                    ranges[path] = analysis.ranges[node]
                continue

            bypass = analysis.bypass(path)
            clamp = node.target in ops.aten.clamp and not bypass
            edges = _input_paths(node, observer, analysis)
            domains = [paths[edge].output for edge in edges]
            first = edges[0]
            source = domains[0]
            fake = None
            desired = analysis.facts.anchors.get(node)
            after = None
            if bypass and source is not None and is_mx_dtype(source.dtype):
                raise NotYetSupportedError(
                    f"Clamp {node.name} on {source.dtype} requires a direct affine "
                    f"output marker. Cannot compose it with {observer}."
                )
            if clamp:
                domain, fake = _clamp(
                    ep,
                    analysis,
                    node,
                    observer,
                    source,
                    exact.get(first, {}),
                    ranges.get(first),
                )
            elif node.target == _CAT:
                domain, proof = _concat(
                    node, observer, edges, analysis, domains, exact, ranges
                )
                if domain is not None and (
                    TensorDomain.from_qparam(domain) in proof
                    or all(
                        src is not None and same_domain(src, domain) for src in domains
                    )
                ):
                    exact[path] = proof
            elif node.target == _SPLIT or bypass or source is None:
                domain = source
            else:
                domain = map_transport_domain(source, node)
            if desired is not None and (
                domain is None or not same_domain(domain, desired)
            ):
                if domain is None:
                    raise NotYetSupportedError(
                        f"Unproven transport source {first} for {node.name}: {desired}."
                    )
                after = desired
            convert = tuple(
                dict.fromkeys(
                    edge[0]
                    for edge, src in zip(edges, domains)
                    if domain is not None
                    and (clamp or node.target == _CAT)
                    and (src is None or not same_domain(src, domain))
                )
            )
            decision = Decision(
                domain,
                edges,
                convert,
                fake,
                analysis.limits(path),
                after,
                bypass,
                (
                    clamp_guards(source, domain, analysis.limits(path), fake)
                    if clamp
                    else ()
                ),
            )
            paths[path] = decision
            _record_storage(path, decision, exact, ranges)

    sources = {q: _edge(r.source, q, analysis) for q, r in analysis.observers.items()}
    identities = frozenset(
        q
        for q, edge in sources.items()
        if _identity(analysis.observers[q], paths[edge].output)
    )
    return BasicPlan(paths, sources, identities)


def _validate_adapter(node, domain):
    if (
        domain is None
        or domain.dtype not in ("uint4", "uint8", "int16")
        or domain.quantized_dimension is not None
        or len(domain.scale or ()) != 1
        or len(domain.zero_point or ()) != 1
    ):
        raise NotYetSupportedError(
            f"Unsupported per-tensor affine conversion at {node}: {domain}"
        )


def validate_plan(ep: ExportedProgram, analysis: PathAnalysis, plan: BasicPlan) -> None:
    """Check edge coverage, storage and effects before erasing a single marker."""
    facts = analysis.facts
    if (
        tuple(ep.graph.nodes) != facts.nodes
        or set(plan.sources) != set(analysis.observers)
        or not plan.identities.issubset(plan.sources)
    ):
        raise ValueError("Transport plan does not cover the original quantizers")
    # Materialization uses this dependency order and reserves the original
    # node for the raw path whenever one exists.
    if tuple(plan.paths) != tuple(
        (node, q) for node in facts.nodes for q in _paths(node, analysis)
    ):
        raise ValueError("Incomplete raw or quantized transport paths")
    for node, domain in facts.anchors.items():
        actual = plan.paths[node, None].output
        if actual is None or not same_domain(domain, actual):
            raise ValueError(f"Changed transport anchor {node}: {domain} -> {actual}")
    for node, users in analysis.raw.items():
        if (node, None) not in plan.paths:
            raise ValueError(f"Missing raw value {node} for {users}")
    exact: dict[_Path, _Grids] = {}
    ranges: dict[_Path, _Range] = {}
    for path, decision in plan.paths.items():
        node, observer = path
        if node not in analysis.inputs:
            if decision != Decision(_ordinary(node, analysis, plan.paths)):
                raise ValueError(f"Changed producer or input ABI at {node}")
            extent = (
                _extent(decision.domain)
                if decision.domain
                else analysis.ranges.get(node)
            )
            if extent is not None:
                ranges[path] = extent
            continue
        bypass = analysis.bypass(path)
        clamp = node.target in ops.aten.clamp and not bypass
        expected = _input_paths(node, observer, analysis)
        if (
            decision.inputs != expected
            or decision.bounds != analysis.limits(path)
            or decision.bypass != bypass
        ):
            raise ValueError(f"Changed source or bounds at {node} for {observer}")
        domains = [plan.paths[edge].output for edge in expected]
        first = expected[0]
        if node.target == _CAT:
            storage, proof = _concat(
                node, observer, expected, analysis, domains, exact, ranges
            )
            if storage != decision.domain:
                raise ValueError(f"Unproven Concat storage at {node} for {observer}")
            if storage is not None and (
                TensorDomain.from_qparam(storage) in proof
                or all(src is not None and same_domain(src, storage) for src in domains)
            ):
                exact[path] = proof
        if clamp:
            request = analysis.observers.get(observer) if observer is not None else None
            if domains[0] is None or is_mx_dtype(domains[0].dtype):
                valid = (decision.domain, decision.from_fake) == _clamp(
                    ep, analysis, node, observer, domains[0], {}, None
                )
            else:
                valid = _preserves(
                    ep,
                    analysis,
                    node,
                    request,
                    domains[0],
                    exact.get(first, {}),
                    ranges.get(first),
                    decision.domain,
                    decision.from_fake,
                )
            if not valid or decision.guards != clamp_guards(
                domains[0], decision.domain, decision.bounds, decision.from_fake
            ):
                raise ValueError(
                    f"Invalid Clamp effect at {node} for {observer}: {decision.domain}"
                )
        if decision.after is not None:
            if node not in facts.anchors:
                raise ValueError(f"Unexpected requantization after {node}")
            _validate_adapter(node, decision.after)
        if decision.convert and not (clamp or node.target == _CAT):
            raise ValueError(f"Unexpected conversion before layout {node}")
        _record_storage(path, decision, exact, ranges)
        for edge in decision.inputs:
            src = plan.paths[edge].output
            if edge[0] in decision.convert:
                _validate_adapter(node, decision.domain)
                src = decision.domain
            if src is None and decision.domain is None:
                continue
            if src is not None and is_transport(node):
                src = map_transport_domain(src, node)
            if (
                src is None
                or decision.domain is None
                or not same_domain(src, decision.domain)
            ):
                raise NotYetSupportedError(
                    f"Invalid transport {edge} -> {node} for {observer}: {src} vs {decision.domain}"
                )
    for q, request in analysis.observers.items():
        source = plan.sources[q]
        if source != _edge(request.source, q, analysis):
            raise ValueError(f"Changed quantizer input {request.source} -> {q}")
        actual = plan.paths[source].output
        validate_quantize(
            q, destination=request.domain, preserve_clipping=q in facts.clipping
        )
        if not is_mx_dtype(request.domain.dtype) and request.effect != tuple(
            _arg(q, i) for i in (3, 4, 5)
        ):
            raise ValueError(f"Changed quantizer range or dtype at {q}")
        if (q in plan.identities) != _identity(request, actual):
            raise ValueError(
                f"Cannot erase sequential quantization or clipping {source} -> {q}: {request.domain}"
            )
