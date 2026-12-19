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

"""Exercise the internal resolver policy in the real conversion pipeline."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tico
from tico.circle import CircleDocument
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains
from tico.utils.passes import PassManager


def export_basic(model, inputs, *, optimize=True, inspect_plan=None) -> CircleDocument:
    resolver = ResolveTransportDomains(basic_plan=True)
    run = PassManager.run
    scheduled = []

    def capture(ep, observations):
        plan = ResolveTransportDomains.plan_basic(ep, observations)
        if inspect_plan is not None and plans.call_count == 1:
            inspect_plan(observations, plan)
        return plan

    def track_bundle(manager, ep):
        run(manager, ep)
        if resolver in manager.passes:
            scheduled.append(calls.call_count)

    with (
        patch.object(PassManager, "run", track_bundle),
        patch(
            "tico.utils.convert.ResolveTransportDomains", return_value=resolver
        ) as factory,
        patch.object(resolver, "call", wraps=resolver.call) as calls,
        patch.object(resolver, "plan_basic", side_effect=capture) as plans,
        patch.object(
            ResolveTransportDomains,
            "_forward_known_domains",
            side_effect=AssertionError("unexpected shared resolution"),
        ),
        tempfile.TemporaryDirectory() as directory,
    ):
        path = Path(directory) / "basic.circle"
        tico.convert(
            model, inputs, config=tico.CompileConfigV1(circle_optimize=optimize)
        ).save(path)
        factory.assert_called_once()
        # Initial lowering, at least one RESTART and the final refresh.
        assert len(scheduled) == 1 and scheduled[0] >= 2
        assert calls.call_count == scheduled[0] + 1 == plans.call_count
        document = CircleDocument.load(path)
        document.verify(raise_on_error=True)
        return document


def assert_grid(test, tensor, shape, scale, dtype=np.int16):
    test.assertEqual(tensor.dtype, dtype)
    test.assertEqual(tuple(tensor.shape), tuple(shape))
    q = tensor.quantization
    test.assertIsNotNone(q)
    test.assertEqual(q.scale, (float(np.float32(scale)),))
    test.assertEqual(q.zero_point, (128 if dtype == np.uint8 else 0,))
    test.assertEqual(q.quantized_dimension, 0)
