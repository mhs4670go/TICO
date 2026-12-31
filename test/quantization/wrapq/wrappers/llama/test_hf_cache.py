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

"""Persistent Llama cache storage across empty prefill and two cached decodes."""

import unittest
from copy import copy
from typing import Any

import torch

from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.utils.version import has_transformers_for
from tico.quantization.wrapq.wrappers.llama.quant_attention import QuantLlamaAttention

from transformers import cache_utils

from test.quantization.quant_spec_helpers import make_affine_ptq_config


@unittest.skipUnless(has_transformers_for("llama"), "requires Transformers Llama")
class TestLlamaHFCache(unittest.TestCase):
    def _attention(self, *, profile="npu_export", dtype=DType.uint(8)):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention

        torch.manual_seed(43)
        config = LlamaConfig(
            hidden_size=8,
            intermediate_size=16,
            vocab_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            attention_dropout=0.0,
            max_position_embeddings=8,
        )
        config._attn_implementation = "eager"
        # Use a nonzero layer to detect reading layer zero's cache length.
        attention = QuantLlamaAttention(
            LlamaAttention(config, layer_idx=1),
            layer_idx=1,
            qcfg=make_affine_ptq_config(dtype=dtype, model_args={"profile": profile}),
        ).eval()
        attention.enable_calibration()
        with torch.no_grad():
            attention(*self._inputs(attention, 0, 3), use_cache=True)
        attention.freeze_qparams()
        if dtype == DType.uint(8):
            storage, compute, szp, czp = 0.03125, 0.0859375, 113, 91
        else:
            storage, compute, szp, czp = 0.000244140625, 0.00067138671875, 0, 0
        for observer in (attention.obs_new_k, attention.obs_new_v):
            assert isinstance(observer, AffineObserverBase)
            observer.load_qparams(torch.tensor(storage), torch.tensor(szp))
        for observer in (attention.obs_present_key, attention.obs_present_value):
            assert isinstance(observer, AffineObserverBase)
            observer.load_qparams(torch.tensor(compute), torch.tensor(czp))
        return attention, config

    @staticmethod
    def _inputs(attention, start, length):
        hidden = torch.sin(
            torch.arange(start * 8, (start + length) * 8).float() * 0.17
        ).reshape(1, length, 8)
        phase = (
            torch.arange(start, start + length).float().view(1, length, 1) + 0.4
        ) * torch.tensor([0.1, 0.7, 0.1, 0.7])
        cos, sin = phase.cos(), phase.sin()
        if attention.attn_options.rope == "pre_negated_sin":
            sin[..., :2] = -sin[..., :2]
        return hidden, (cos, sin)

    @staticmethod
    def _empty_cache(kind, config):
        from transformers.cache_utils import DynamicCache, StaticCache

        if kind == "tuple":
            return (torch.empty(1, 1, 0, 4), torch.empty(1, 1, 0, 4))
        if kind == "dynamic":
            return DynamicCache(config=config)
        return StaticCache(config=config, max_cache_len=8)

    @staticmethod
    def _storage(attention, cache):
        if isinstance(cache, tuple):
            return cache
        storage = attention._get_layer_kv_from_cache(cache)
        assert storage is not None
        length = int(cache.get_seq_length(attention.layer_idx))
        return tuple(tensor[..., :length, :] for tensor in storage)

    @staticmethod
    def _snapshot_hf_buffers(cache):
        # Legacy conversion can drop all layers after the first empty slot.
        return tuple(
            tuple(
                tensor.detach().clone() if tensor is not None else None
                for tensor in (layer.keys, layer.values)
            )
            for layer in cache.layers
        )

    def test_rejects_invalid_past_geometry_in_both_layouts(self):
        valid = torch.ones(1, 1, 2, 4)
        for profile in ("npu_export", "reference_eval"):
            attention, _ = self._attention(profile=profile)
            args = self._inputs(attention, 2, 1)
            for issue, pair in (
                ("rank", (valid[0], valid[0])),
                ("empty vector", (torch.empty(0), torch.empty(0))),
                ("batch", (valid.repeat(2, 1, 1, 1),) * 2),
                ("heads", (valid.repeat(1, 2, 1, 1),) * 2),
                ("head_dim", (valid[..., :2],) * 2),
                ("length", (valid, valid[:, :, :1])),
                ("missing value", (valid, None)),
                ("extra tensor", (valid, valid, valid)),
            ):
                with self.subTest(profile=profile, issue=issue):
                    with self.assertRaisesRegex(ValueError, "Llama cache"):
                        attention(*args, past_key_value=pair, use_cache=False)

    def test_checks_raw_hf_buffers_even_with_zero_occupied_length(self):
        attention, config = self._attention()
        for kind in ("dynamic", "static"):
            for heads in (1, 2):
                with self.subTest(kind=kind, heads=heads):
                    cache = self._empty_cache(kind, config)
                    empty = torch.empty(1, heads, 0, 4)
                    cache.update(
                        empty,
                        empty,
                        1,
                        cache_kwargs={"cache_position": torch.arange(0)},
                    )
                    args = self._inputs(attention, 0, 1)
                    if heads == 1:
                        attention(*args, past_key_value=cache, use_cache=False)
                    else:
                        with self.assertRaisesRegex(ValueError, "Llama cache"):
                            attention(*args, past_key_value=cache, use_cache=False)

    def test_early_initialized_cache_accepts_first_write(self):
        from transformers.cache_utils import Cache, DynamicLayer

        attention, config = self._attention()
        args = self._inputs(attention, 0, 1)
        expected = attention(*args, use_cache=True, cache_output_mode="delta")
        for cache in (
            self._empty_cache("dynamic", config),
            self._empty_cache("static", config),
            Cache(layers=[DynamicLayer(), DynamicLayer()]),
        ):
            with self.subTest(kind=type(cache).__name__):
                cache.early_initialization(1, 1, 4, torch.float32, torch.device("cpu"))
                actual = attention(
                    *args,
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=torch.tensor([0]),
                    cache_output_mode="delta",
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(
                    self._storage(attention, cache), expected[2], atol=0, rtol=0
                )

    def test_rejects_unpaired_value_before_slicing_dynamic_cache(self):
        attention, config = self._attention()
        # DynamicCache reports the key length. Slicing first hides the extra value.
        for length in (0, 2):
            with self.subTest(length=length):
                cache = self._empty_cache("dynamic", config)
                key = torch.ones(1, 1, length, 4)
                value = -torch.ones(1, 1, length + 1, 4)
                cache.update(key, value, 1)
                with self.assertRaisesRegex(ValueError, "Llama cache"):
                    attention(
                        *self._inputs(attention, length, 1),
                        past_key_value=cache,
                        use_cache=True,
                    )
                layer = cache.layers[1]
                torch.testing.assert_close(
                    (layer.keys, layer.values), (key, value), atol=0, rtol=0
                )

    def test_attention_checks_static_capacity_only_for_writes(self):
        for profile in ("npu_export", "reference_eval"):
            with self.subTest(profile=profile):
                attention, config = self._attention(profile=profile)
                cache = self._empty_cache("static", config)
                with self.assertRaisesRegex(ValueError, "capacity 8"):
                    attention(
                        *self._inputs(attention, 0, 9),
                        past_key_value=cache,
                        use_cache=True,
                    )
                self.assertEqual(int(cache.get_seq_length(1)), 0)

                attention(
                    *self._inputs(attention, 0, 8),
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=torch.arange(8),
                )
                before = tuple(t.clone() for t in self._storage(attention, cache))
                args = self._inputs(attention, 8, 1)
                result = attention(*args, past_key_value=cache, use_cache=False)
                self.assertEqual(result[1].size(-1), 9)
                with self.assertRaisesRegex(ValueError, "capacity 8"):
                    attention(
                        *args,
                        past_key_value=cache,
                        use_cache=True,
                        cache_position=torch.tensor([8]),
                        cache_output_mode="delta",
                    )
                self.assertEqual(int(cache.get_seq_length(1)), 8)
                torch.testing.assert_close(
                    self._storage(attention, cache), before, atol=0, rtol=0
                )

    def test_sliding_window_is_not_an_append_limit(self):
        attention, config = self._attention()
        config.sliding_window = 3
        cache = self._empty_cache("dynamic", config)
        past = torch.ones(1, 1, 3, 4)
        cache.update(past, -past, 1)
        self.assertTrue(cache.layers[1].is_sliding)
        self.assertEqual(cache.layers[1].sliding_window, 3)
        attention(
            *self._inputs(attention, 3, 1),
            past_key_value=cache,
            use_cache=True,
        )
        self.assertEqual(int(cache.get_seq_length(1)), 4)

    def test_legacy_sliding_window_is_not_an_append_limit(self):
        from unittest.mock import Mock, patch

        from transformers.cache_utils import Cache

        attention, _ = self._attention()
        past = torch.ones(1, 1, 3, 4)
        # Some older releases expose a single flag for all K/V buffers.
        cache = Mock(spec=Cache, layers=None, is_sliding=True, max_cache_len=3)
        cache.key_cache = [None, past]
        cache.value_cache = [None, -past]
        cache.get_max_length = Mock(return_value=3)

        def normalize(occupied, incoming):
            cache.get_seq_length.return_value = occupied
            return attention._normalize_past_key_value(
                cache, batch_size=1, append_length=incoming
            )

        self.assertIsNone(normalize(0, 4))
        torch.testing.assert_close(normalize(3, 1), (past, -past), atol=0, rtol=0)

        cache.max_cache_len = 4
        with self.assertRaisesRegex(ValueError, "static sliding window of 4"):
            normalize(3, 1)

        cache.max_cache_len = 3

        # Transformers 4.53 exposes the cache type without is_sliding.
        class LegacySlidingWindowCache(Cache):
            pass

        legacy = Mock(spec=LegacySlidingWindowCache, layers=None, max_cache_len=3)
        legacy.key_cache, legacy.value_cache = cache.key_cache, cache.value_cache
        legacy.get_seq_length.return_value = 3
        legacy.get_max_length = Mock(return_value=3)
        with patch.object(
            cache_utils, "SlidingWindowCache", LegacySlidingWindowCache, create=True
        ):
            restored = attention._normalize_past_key_value(
                legacy, batch_size=1, append_length=1
            )
            torch.testing.assert_close(restored, (past, -past), atol=0, rtol=0)

        cache.is_sliding = False
        with self.assertRaisesRegex(ValueError, "capacity 3"):
            normalize(3, 1)

    def test_tuple_dynamic_static_storage_survives_two_decodes(self):
        for profile in ("npu_export", "reference_eval"):
            for dtype in (DType.uint(8), DType.int(16)):
                attention, config = self._attention(profile=profile, dtype=dtype)
                for mode in ("delta", "present"):
                    for kind in ("tuple", "dynamic", "static"):
                        with self.subTest(
                            profile=profile, dtype=dtype, mode=mode, kind=kind
                        ):
                            cache: Any = self._empty_cache(kind, config)
                            expected_cache = self._empty_cache("tuple", config)
                            start = 0
                            differs_from_compute = False
                            for length in (3, 1, 1):
                                before = tuple(
                                    tensor.clone() for tensor in expected_cache
                                )
                                args = self._inputs(attention, start, length)
                                position = torch.arange(start, start + length)
                                # Reading the compute branch without an update must
                                # leave the persistent allocation and values intact.
                                if start:
                                    saved = tuple(
                                        tensor.clone()
                                        for tensor in self._storage(attention, cache)
                                    )
                                    with torch.no_grad():
                                        attention(
                                            *args,
                                            past_key_value=cache,
                                            use_cache=False,
                                            cache_position=position,
                                        )
                                    for actual, previous in zip(
                                        self._storage(attention, cache), saved
                                    ):
                                        torch.testing.assert_close(
                                            actual, previous, atol=0, rtol=0
                                        )
                                with torch.no_grad():
                                    expected = attention(
                                        *args,
                                        past_key_value=expected_cache,
                                        use_cache=True,
                                        cache_output_mode="delta",
                                        cache_position=position,
                                    )
                                    actual = attention(
                                        *args,
                                        past_key_value=cache,
                                        use_cache=True,
                                        cache_output_mode=mode,
                                        cache_position=position,
                                    )
                                for result, reference in zip(actual[:2], expected[:2]):
                                    torch.testing.assert_close(
                                        result, reference, atol=0, rtol=0
                                    )
                                delta = expected[2]
                                expected_cache = tuple(
                                    torch.cat((old, new), dim=2)
                                    for old, new in zip(expected_cache, delta)
                                )
                                if kind == "tuple":
                                    cache = (
                                        tuple(
                                            torch.cat((old, new), dim=2)
                                            for old, new in zip(cache, actual[2])
                                        )
                                        if mode == "delta"
                                        else actual[2]
                                    )
                                elif mode == "present":
                                    self.assertIs(actual[2], cache)
                                if mode == "delta":
                                    for result, reference in zip(actual[2], delta):
                                        torch.testing.assert_close(
                                            result, reference, atol=0, rtol=0
                                        )
                                storage = self._storage(attention, cache)
                                for result, reference, old, observer, compute in zip(
                                    storage,
                                    expected_cache,
                                    before,
                                    (attention.obs_new_k, attention.obs_new_v),
                                    (
                                        attention.obs_present_key,
                                        attention.obs_present_value,
                                    ),
                                ):
                                    self.assertEqual(result.shape[-2], start + length)
                                    torch.testing.assert_close(
                                        result, reference, atol=0, rtol=0
                                    )
                                    torch.testing.assert_close(
                                        result[..., :start, :], old, atol=0, rtol=0
                                    )
                                    torch.testing.assert_close(
                                        result,
                                        observer.fake_quant(result),
                                        atol=0,
                                        rtol=0,
                                    )
                                    differs_from_compute |= not torch.equal(
                                        result, compute.fake_quant(result)
                                    )
                                start += length
                            self.assertTrue(differs_from_compute)
                            self.assertEqual(start, 5)

    def test_calibration_cache_normalization_preserves_values(self):
        attention, config = self._attention()
        attention.enable_calibration()
        raw = (
            torch.arange(12).reshape(1, 1, 3, 4).float() * 0.013,
            torch.arange(12).reshape(1, 1, 3, 4).float() * -0.021,
        )
        for kind in ("tuple", "dynamic", "static"):
            with self.subTest(kind=kind):
                cache: Any = raw if kind == "tuple" else self._empty_cache(kind, config)
                if kind != "tuple":
                    cache.update(
                        *raw, 1, cache_kwargs={"cache_position": torch.arange(3)}
                    )
                normalized = attention._normalize_past_key_value(cache, batch_size=1)
                self.assertIsNotNone(normalized)
                assert normalized is not None
                for actual, expected in zip(normalized, raw):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                for actual, expected in zip(self._storage(attention, cache), raw):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def _full_model(self):
        from tico.quantization.wrapq.wrappers.llama.quant_model_for_causal_lm import (
            QuantLlamaForCausalLM,
        )
        from transformers import LlamaForCausalLM

        _, config = self._attention()
        model = QuantLlamaForCausalLM(
            LlamaForCausalLM(config).eval(),
            qcfg=make_affine_ptq_config(model_args={"profile": "npu_export"}),
        ).eval()
        model.enable_calibration()
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=True)
        model.freeze_qparams()
        return model, config

    def test_full_model_rejects_bad_second_layer_before_updating_first(self):
        model, config = self._full_model()
        valid = torch.ones(1, 1, 2, 4)
        extra = torch.ones(1, 2, 2, 4)
        for kind in ("tuple", "dynamic", "static"):
            with self.subTest(kind=kind):
                cache: Any = ((valid, -valid), (extra, -extra))
                if kind != "tuple":
                    cache = self._empty_cache(kind, config)
                    for idx, key in enumerate((valid, extra)):
                        cache.update(
                            key,
                            -key,
                            idx,
                            cache_kwargs={"cache_position": torch.arange(2)},
                        )
                with self.assertRaisesRegex(ValueError, "Llama cache"):
                    model(
                        input_ids=torch.tensor([[3]]),
                        past_key_values=cache,
                        use_cache=True,
                    )
                if kind != "tuple":
                    self.assertEqual(int(cache.get_seq_length(0)), 2)

        # Legacy conversion can silently skip an incomplete pair.
        with self.assertRaisesRegex(ValueError, "Llama cache"):
            model(
                input_ids=torch.tensor([[3]]),
                past_key_values=((valid, -valid), (valid, None)),
                use_cache=True,
            )

    def test_full_model_checks_fixed_layer_slots_only_for_writes(self):
        model, config = self._full_model()
        short_config = copy(config)
        short_config.num_hidden_layers = 1
        token = torch.tensor([[1]])
        expected = model(input_ids=token, use_cache=False).logits
        for kind in ("dynamic", "static"):
            with self.subTest(kind=kind):
                cache = self._empty_cache(kind, short_config)
                result = model(input_ids=token, past_key_values=cache, use_cache=False)
                torch.testing.assert_close(result.logits, expected, atol=0, rtol=0)
                with self.assertRaisesRegex(ValueError, "no writable slot for layer 1"):
                    model(input_ids=token, past_key_values=cache, use_cache=True)
                self.assertEqual(len(cache.layers), 1)
                self.assertEqual(int(cache.get_seq_length(0)), 0)
                self.assertFalse(cache.layers[0].is_initialized)

    def test_full_model_allows_lazy_layer_creation(self):
        from transformers.cache_utils import DynamicCache

        model, _ = self._full_model()
        cache = DynamicCache()
        tokens = torch.tensor([[1, 2]])
        expected = model(input_ids=tokens, use_cache=True)
        result = model(input_ids=tokens, past_key_values=cache, use_cache=True)
        self.assertEqual(len(cache.layers), 2)
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [2, 2])
        torch.testing.assert_close(result.logits, expected.logits, atol=0, rtol=0)

    def test_dynamic_cache_checks_static_layer_before_any_update(self):
        from transformers.cache_utils import DynamicCache, StaticLayer

        model, config = self._full_model()
        cache = DynamicCache(config=config)
        cache.layers[1] = StaticLayer(max_cache_len=1)
        with self.assertRaisesRegex(ValueError, "layer 1.*capacity 1"):
            model(
                input_ids=torch.tensor([[1, 2]]), past_key_values=cache, use_cache=True
            )
        for layer in cache.layers:
            assert isinstance(layer, cache_utils.CacheLayerMixin)
            self.assertFalse(layer.is_initialized)

    def test_full_model_rejects_unequal_occupied_lengths_before_any_update(self):
        model, config = self._full_model()
        for kind in ("dynamic", "static"):
            for lengths in ((2, 1), (2, 0), (0, 2)):
                with self.subTest(kind=kind, lengths=lengths):
                    cache = self._empty_cache(kind, config)
                    for idx, length in enumerate(lengths):
                        if length:
                            past = torch.ones(1, 1, length, 4)
                            cache.update(
                                past,
                                -past,
                                idx,
                                cache_kwargs={"cache_position": torch.arange(length)},
                            )
                    before = self._snapshot_hf_buffers(cache)
                    with self.assertRaisesRegex(ValueError, "occupied length"):
                        model(
                            input_ids=torch.tensor([[3]]),
                            past_key_values=cache,
                            use_cache=True,
                        )
                    self.assertEqual(
                        tuple(int(cache.get_seq_length(i)) for i in (0, 1)), lengths
                    )
                    torch.testing.assert_close(
                        self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
                    )

    def test_full_model_rejects_truncated_sliding_history_before_any_update(self):
        model, config = self._full_model()
        config = copy(config)
        config.sliding_window = 3
        config.layer_types = ["full_attention", "sliding_attention"]
        # Dynamic layers retain window - 1 tokens. Static layers retain window.
        for kind, length in (("dynamic", 3), ("static", 4)):
            with self.subTest(kind=kind):
                cache = self._empty_cache(kind, config)
                model(
                    input_ids=torch.arange(1, length + 1).unsqueeze(0),
                    past_key_values=cache,
                    use_cache=True,
                )
                self.assertEqual(cache.layers[1].keys.size(2), length - 1)
                before = self._snapshot_hf_buffers(cache)
                with self.assertRaisesRegex(ValueError, "Llama cache.*shared mask"):
                    model(
                        input_ids=torch.tensor([[5]]),
                        past_key_values=cache,
                        use_cache=True,
                    )
                self.assertEqual(
                    [int(cache.get_seq_length(i)) for i in (0, 1)], [length, length]
                )
                torch.testing.assert_close(
                    self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
                )

    def test_full_model_accepts_shared_mask_for_retained_sliding_keys(self):
        model, config = self._full_model()
        config = copy(config)
        config.sliding_window = 3
        config.layer_types = ["sliding_attention", "sliding_attention"]
        cache = self._empty_cache("dynamic", config)
        model(
            input_ids=torch.tensor([[1, 2, 3]]), past_key_values=cache, use_cache=True
        )
        # Both layers retain two keys, but RoPE still starts at position three.
        token = torch.tensor([[4]])
        expected = model(
            input_ids=token,
            past_key_values=self._snapshot_hf_buffers(cache),
            position_ids=torch.tensor([[3]]),
            use_cache=False,
        )
        result = model(
            input_ids=token,
            past_key_values=cache,
            attention_mask=torch.zeros(1, 1, 3),
            use_cache=True,
        )
        torch.testing.assert_close(result.logits, expected.logits, atol=0, rtol=0)
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [4, 4])

    def test_full_model_rejects_short_or_missing_legacy_history(self):
        model, _ = self._full_model()
        past = torch.ones(1, 1, 2, 4)
        full = (past, -past)
        short = (past[:, :, :1], -past[:, :, :1])
        for layers in ((full,), (full, short), (full, (None, None)), (None, full)):
            with (
                self.subTest(layers=layers),
                self.assertRaisesRegex(ValueError, "occupied length"),
            ):
                model(
                    input_ids=torch.tensor([[3]]),
                    past_key_values=layers,
                    use_cache=True,
                )

    def test_full_model_checks_later_static_capacity_before_any_update(self):
        from transformers.cache_utils import StaticCache

        model, config = self._full_model()
        cache = self._empty_cache("static", config)
        # Only the second layer lacks space for the two-token append.
        cache.layers[1] = StaticCache(config=config, max_cache_len=3).layers[1]
        model(input_ids=torch.tensor([[1, 2]]), past_key_values=cache, use_cache=True)
        before = self._snapshot_hf_buffers(cache)
        with self.assertRaisesRegex(ValueError, "layer 1.*capacity 3"):
            model(
                input_ids=torch.tensor([[3, 4]]), past_key_values=cache, use_cache=True
            )
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [2, 2])
        torch.testing.assert_close(
            self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
        )

    def test_full_model_checks_actual_static_allocation_before_any_update(self):
        model, config = self._full_model()
        cache = self._empty_cache("static", config)
        cache.early_initialization(1, 1, 4, torch.float32, torch.device("cpu"))
        # The cache still advertises eight positions after both buffers shrink.
        layer = cache.layers[1]
        layer.keys = layer.keys[:, :, :1, :]
        layer.values = layer.values[:, :, :1, :]
        before = self._snapshot_hf_buffers(cache)
        with self.assertRaisesRegex(ValueError, "layer 1.*capacity 1"):
            model(
                input_ids=torch.tensor([[1, 2]]), past_key_values=cache, use_cache=True
            )
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [0, 0])
        torch.testing.assert_close(
            self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
        )

    def test_invalid_static_slots_rejected_before_any_layer_writes(self):
        model, config = self._full_model()
        for sliding in (False, True):
            cfg = copy(config)
            if sliding:
                cfg.sliding_window = 3
                cfg.layer_types = ["full_attention", "sliding_attention"]
            for shape in (None, (0,), (1, 1, 1, 4)):
                with self.subTest(sliding=sliding, shape=shape):
                    cache = self._empty_cache("static", cfg)
                    cache.early_initialization(
                        1, 1, 4, torch.float32, torch.device("cpu")
                    )
                    layer = cache.layers[1]
                    layer.keys = None if shape is None else torch.zeros(shape)
                    layer.values = None if shape is None else torch.zeros(shape)
                    before = self._snapshot_hf_buffers(cache)
                    with self.assertRaisesRegex(ValueError, "Llama cache"):
                        model(
                            input_ids=torch.tensor([[1, 2]]),
                            past_key_values=cache,
                            use_cache=True,
                        )
                    torch.testing.assert_close(
                        self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
                    )
                    self.assertEqual(int(cache.get_seq_length(0)), 0)
                    if hasattr(layer, "cumulative_length"):
                        self.assertEqual(int(layer.cumulative_length), 0)
                    if hasattr(layer, "cumulative_length_int"):
                        self.assertEqual(layer.cumulative_length_int, 0)

    def test_full_model_decode_adapter_returns_delta_and_preserves_hf_cache(self):
        from tico.quantization.wrapq.utils.static_export import prepared_static_export

        model, config = self._full_model()
        adapter = model.as_export_module("decode")
        text_model: Any = model.model.wrapped
        for kind in ("tuple", "dynamic", "static"):
            with self.subTest(kind=kind), torch.no_grad():
                cache: Any = () if kind == "tuple" else self._empty_cache(kind, config)
                prefill = model(
                    input_ids=torch.tensor([[1, 2, 3]]),
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = prefill.past_key_values
                with prepared_static_export(adapter, 8):
                    for token, past_len in ((4, 3), (5, 4)):
                        full = (
                            cache
                            if kind == "tuple"
                            else text_model._cache_to_legacy(cache)
                        )
                        before = tuple(
                            (
                                key[:, :, :past_len].clone(),
                                value[:, :, :past_len].clone(),
                            )
                            for key, value in full
                        )
                        ids = torch.tensor([[token]])
                        expected = model(
                            input_ids=ids,
                            past_key_values=before,
                            use_cache=True,
                            return_dict=True,
                        )
                        logits, delta = adapter(ids, cache)
                        torch.testing.assert_close(
                            logits, expected.logits, atol=0, rtol=0
                        )
                        self.assertEqual(len(delta), config.num_hidden_layers)
                        for actual, full_layer in zip(delta, expected.past_key_values):
                            for result, reference in zip(actual, full_layer):
                                self.assertEqual(result.shape, (1, 1, 1, 4))
                                torch.testing.assert_close(
                                    result, reference[:, :, -1:], atol=0, rtol=0
                                )
                        if kind == "tuple":
                            cache = tuple(
                                tuple(
                                    torch.cat((old, new), dim=2)
                                    for old, new in zip(prefix, addition)
                                )
                                for prefix, addition in zip(before, delta)
                            )
                        full = (
                            cache
                            if kind == "tuple"
                            else text_model._cache_to_legacy(cache)
                        )
                        for current, prefix, expected_layer in zip(
                            full, before, expected.past_key_values
                        ):
                            for result, old, reference in zip(
                                current, prefix, expected_layer
                            ):
                                torch.testing.assert_close(
                                    result[:, :, :past_len], old, atol=0, rtol=0
                                )
                                torch.testing.assert_close(
                                    result[:, :, : past_len + 1],
                                    reference,
                                    atol=0,
                                    rtol=0,
                                )
