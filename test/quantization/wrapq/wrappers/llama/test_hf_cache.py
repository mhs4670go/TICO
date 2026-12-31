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
from tico.quantization.wrapq.wrappers.llama.cache import raw_layer_kv
from tico.quantization.wrapq.wrappers.llama.quant_attention import QuantLlamaAttention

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
        storage = raw_layer_kv(cache, attention.layer_idx)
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

    def test_rejects_invalid_past_key_value_geometry(self):
        valid = torch.zeros(1, 1, 2, 4)
        for profile in ("npu_export", "reference_eval"):
            attention, _ = self._attention(profile=profile)
            args = self._inputs(attention, 2, 1)
            for shape in (
                (1, 2, 4),
                (2, 1, 2, 4),
                (1, 0, 2, 4),
                (1, 2, 2, 4),
                (1, 1, 2, 8),
            ):
                with self.subTest(profile=profile, shape=shape):
                    past = (torch.zeros(shape), torch.ones(shape))
                    with self.assertRaisesRegex(ValueError, "Llama cache"):
                        attention(*args, past_key_value=past, use_cache=False)
            for issue, invalid in (
                ("length", (valid, valid[:, :, :1])),
                ("missing value", (valid, None)),
                ("extra tensor", (valid, valid, valid)),
            ):
                with self.subTest(profile=profile, issue=issue):
                    with self.assertRaisesRegex(ValueError, "Llama cache"):
                        attention(*args, past_key_value=invalid)

    def test_rejects_extra_hf_cache_heads_before_update(self):
        attention, config = self._attention()
        for kind in ("dynamic", "static"):
            for length in (0, 2):
                with self.subTest(kind=kind, length=length):
                    cache = self._empty_cache(kind, config)
                    past = torch.ones(1, 2, length, 4)
                    cache.update(
                        past,
                        -past,
                        1,
                        cache_kwargs={"cache_position": torch.arange(length)},
                    )
                    with self.assertRaisesRegex(ValueError, "Llama cache"):
                        attention(
                            *self._inputs(attention, length, 1),
                            past_key_value=cache,
                            use_cache=True,
                            cache_position=torch.tensor([length]),
                            cache_output_mode="delta",
                        )
                    self.assertEqual(int(cache.get_seq_length(1)), length)

    def test_rejects_mismatched_hf_cache_lengths_before_slicing(self):
        attention, config = self._attention()
        # DynamicCache reports the key length, so slicing first hides the
        # unpaired value and shifts every later delta by one position.
        for length in (0, 2):
            with self.subTest(length=length):
                cache = self._empty_cache("dynamic", config)
                key = torch.ones(1, 1, length, 4)
                value = torch.ones(1, 1, length + 1, 4)
                cache.update(key, value, 1)
                with self.assertRaisesRegex(ValueError, "Llama cache"):
                    attention(
                        *self._inputs(attention, length, 1),
                        past_key_value=cache,
                        use_cache=True,
                    )
                self.assertEqual(int(cache.get_seq_length(1)), length)
                torch.testing.assert_close(
                    raw_layer_kv(cache, 1),
                    (key, value),
                    atol=0,
                    rtol=0,
                )

    def test_accepts_matching_zero_length_allocations(self):
        attention, config = self._attention()
        empty = torch.empty(1, 1, 0, 4)
        for kind in ("dynamic", "static"):
            for early in (False, True):
                with self.subTest(kind=kind, early=early):
                    cache = self._empty_cache(kind, config)
                    if early:
                        cache.early_initialization(1, 1, 4, empty.dtype, empty.device)
                    else:
                        cache.update(
                            empty,
                            empty,
                            1,
                            cache_kwargs={"cache_position": torch.arange(0)},
                        )
                    attention(
                        *self._inputs(attention, 0, 1),
                        past_key_value=cache,
                        use_cache=True,
                        cache_position=torch.tensor([0]),
                    )
                    self.assertEqual(int(cache.get_seq_length(1)), 1)

    def test_skipped_dynamic_layer_can_receive_its_first_write(self):
        from transformers.cache_utils import DynamicCache

        attention, _ = self._attention()
        cache = DynamicCache()
        k = torch.ones(1, 1, 1, 4)
        # Earlier versions reserve skipped layers with paired empty lists.
        cache.update(k, -k, 2)
        self.assertEqual(int(cache.get_seq_length(1)), 0)
        args = self._inputs(attention, 0, 1)
        expected = attention(*args, use_cache=True, cache_output_mode="delta")
        actual = attention(
            *args, past_key_value=cache, use_cache=True, cache_output_mode="delta"
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(int(cache.get_seq_length(1)), 1)
        torch.testing.assert_close(
            self._storage(attention, cache), expected[-1], atol=0, rtol=0
        )

    def test_empty_sentinels_are_specific_to_dynamic_caches(self):
        from unittest.mock import Mock

        from transformers.cache_utils import DynamicCache

        attention, _ = self._attention()
        cache = Mock(spec=DynamicCache)
        cache.key_cache = [[], []]
        cache.value_cache = [[], []]
        cache.get_seq_length.return_value = 0
        self.assertIsNone(attention._normalize_past_key_value(cache, batch_size=1))
        cache.get_seq_length.return_value = 1
        with self.assertRaisesRegex(ValueError, "Llama cache"):
            attention._normalize_past_key_value(cache, batch_size=1)
        pair: tuple[Any, Any]
        for pair in (([], []), (torch.empty(0), torch.empty(0))):
            with self.assertRaisesRegex(ValueError, "Llama cache"):
                attention._normalize_past_key_value(pair, batch_size=1)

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

    def test_full_model_validates_only_executed_layers(self):
        model, _ = self._full_model()
        text_model = model.model.wrapped
        self.assertEqual(len(text_model.layers), 2)
        text_model.config.num_hidden_layers = 1
        cache = model(input_ids=torch.tensor([[1, 2]]), use_cache=True).past_key_values
        legacy = text_model._cache_to_legacy(cache)
        self.assertEqual(len(legacy), 1)
        token = torch.tensor([[3]])
        decoded = model(input_ids=token, past_key_values=cache, use_cache=True)
        self.assertEqual(int(cache.get_seq_length(0)), 3)
        for pairs in (legacy, legacy + (legacy[0],)):
            with self.subTest(pair_count=len(pairs)):
                result = model(input_ids=token, past_key_values=pairs, use_cache=True)
                torch.testing.assert_close(
                    result.logits, decoded.logits, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    result.past_key_values,
                    text_model._cache_to_legacy(cache),
                    atol=0,
                    rtol=0,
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

    def test_full_model_rejects_invalid_later_layer_before_any_update(self):
        model, config = self._full_model()
        for kind in ("dynamic", "static"):
            with self.subTest(kind=kind):
                cache = self._empty_cache(kind, config)
                for idx, heads in enumerate((1, 2)):
                    past = torch.ones(1, heads, 2, 4)
                    cache.update(
                        past,
                        -past,
                        idx,
                        cache_kwargs={"cache_position": torch.arange(2)},
                    )
                before = self._snapshot_hf_buffers(cache)
                with self.assertRaisesRegex(ValueError, "Llama cache"):
                    model(
                        input_ids=torch.tensor([[3]]),
                        past_key_values=cache,
                        use_cache=True,
                    )
                self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [2, 2])
                torch.testing.assert_close(
                    self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
                )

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

    def test_layer_view_separates_storage_history_and_retained_keys(self):
        attention, config = self._attention()
        for kind, sliding, allocated, retained, limit in (
            ("dynamic", False, 4, 4, None),
            ("static", False, 8, 4, 8),
            ("dynamic", True, 2, 2, None),
            ("static", True, 3, 3, 3),
        ):
            with self.subTest(kind=kind, sliding=sliding):
                cfg = copy(config)
                if sliding:
                    cfg.sliding_window = 3
                    cfg.layer_types = ["sliding_attention"] * 2
                cache = self._empty_cache(kind, cfg)
                x = torch.arange(1, 17).view(1, 1, 4, 4).float()
                cache.update(x, -x, 1, cache_kwargs={"cache_position": torch.arange(4)})
                before = self._snapshot_hf_buffers(cache)
                view = attention.cache_view(cache, batch_size=1, append_length=1)
                self.assertEqual(view.seen_length, 4)
                self.assertEqual(view.allocated_length, allocated)
                self.assertEqual(view.retained_length, retained)
                self.assertEqual(view.capacity, limit)
                self.assertEqual(view.is_sliding, sliding)
                keys = x[:, :, -retained:]
                torch.testing.assert_close(
                    view.visible_kv(), (keys, -keys), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    self._snapshot_hf_buffers(cache), before, atol=0, rtol=0
                )

    def test_model_reuses_each_validated_layer_view(self):
        from unittest.mock import patch

        model, config = self._full_model()
        cache = self._empty_cache("static", config)
        model(input_ids=torch.tensor([[1, 2]]), past_key_values=cache, use_cache=True)
        with patch.object(cache, "get_seq_length", wraps=cache.get_seq_length) as read:
            model(input_ids=torch.tensor([[3]]), past_key_values=cache, use_cache=True)
            self.assertEqual([call.args for call in read.call_args_list], [(0,), (1,)])
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [3, 3])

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

    def test_full_model_rejects_incomplete_legacy_pairs(self):
        model, _ = self._full_model()
        past = torch.ones(1, 1, 2, 4)
        for pair in ((past,), (past, None), (None, past), (past, past, past)):
            with (
                self.subTest(pair=pair),
                self.assertRaisesRegex(ValueError, "Llama cache"),
            ):
                model(
                    input_ids=torch.tensor([[3]]),
                    past_key_values=((past, -past), pair),
                    use_cache=True,
                )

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

    @torch.no_grad()
    def test_decode_adapter_returns_all_new_kv_across_sliding_eviction(self):
        from tico.quantization.wrapq.utils.static_export import prepared_static_export

        model, config = self._full_model()
        adapter = model.as_export_module("decode")
        config = copy(config)
        config.sliding_window = 3
        config.layer_types = ["sliding_attention", "sliding_attention"]
        # A three-token block exceeds the two keys retained by a dynamic layer.
        for kind, retained in (("dynamic", 2), ("static", 3)):
            for length in (1, 3):
                with self.subTest(kind=kind, length=length):
                    cache = self._empty_cache(kind, config)
                    model(
                        input_ids=torch.tensor([[1, 2, 3, 4]]),
                        past_key_values=cache,
                        use_cache=True,
                    )
                    ids = torch.arange(5, 5 + length).unsqueeze(0)
                    mask = torch.full((1, length, retained + length), -120.0).triu(
                        diagonal=retained + 1
                    )
                    # An ordinary tuple retains every new token at the same RoPE positions.
                    expected = model(
                        input_ids=ids,
                        past_key_values=self._snapshot_hf_buffers(cache),
                        use_cache=True,
                        attention_mask=mask,
                        position_ids=torch.arange(4, 4 + length).unsqueeze(0),
                    )
                    with prepared_static_export(adapter, 8):
                        logits, delta = adapter(
                            ids, cache, attention_mask=mask, output_attentions=True
                        )
                    torch.testing.assert_close(logits, expected.logits, atol=0, rtol=0)
                    self.assertEqual(len(delta), 2)
                    for idx, pair in enumerate(expected.past_key_values):
                        self.assertEqual(int(cache.get_seq_length(idx)), 4 + length)
                        for new, stored, full in zip(
                            delta[idx],
                            (cache.layers[idx].keys, cache.layers[idx].values),
                            pair,
                            strict=True,
                        ):
                            torch.testing.assert_close(
                                new, full[:, :, -length:], atol=0, rtol=0
                            )
                            torch.testing.assert_close(
                                stored, full[:, :, -retained:], atol=0, rtol=0
                            )

    @torch.no_grad()
    def test_decode_adapter_selects_only_executed_layers(self):
        from tico.quantization.wrapq.utils.static_export import prepared_static_export

        model, config = self._full_model()
        cache = self._empty_cache("static", config)
        model(input_ids=torch.tensor([[1, 2]]), past_key_values=cache, use_cache=True)
        model.model.wrapped.config.num_hidden_layers = 1
        # The attention return policy alone must not replace the ordinary model cache.
        result = model(
            input_ids=torch.tensor([[3]]),
            past_key_values=cache,
            use_cache=True,
            cache_output_mode="delta",
        )
        self.assertIs(result.past_key_values, cache)
        adapter = model.as_export_module("decode")
        with prepared_static_export(adapter, 8):
            _, delta = adapter(torch.tensor([[4]]), cache)
        self.assertEqual(len(delta), 1)
        self.assertEqual([int(cache.get_seq_length(i)) for i in (0, 1)], [4, 2])
        torch.testing.assert_close(
            delta[0],
            (cache.layers[0].keys[:, :, 3:4], cache.layers[0].values[:, :, 3:4]),
            atol=0,
            rtol=0,
        )

    @torch.no_grad()
    def test_exported_decode_adapter_returns_storage_deltas(self):
        from tico.quantization.wrapq.utils.static_export import prepared_static_export

        model, _ = self._full_model()
        cache = model(input_ids=torch.tensor([[1, 2]]), use_cache=True).past_key_values
        past = self._snapshot_hf_buffers(cache)
        ids = torch.tensor([[3]])
        expected = model(input_ids=ids, past_key_values=past, use_cache=True)
        adapter = model.as_export_module("decode")
        with prepared_static_export(adapter, 8):
            program = torch.export.export(adapter, (ids, past), strict=False)
        logits, delta = program.module()(ids, past)
        expected_delta = tuple(
            (k[:, :, -1:], v[:, :, -1:]) for k, v in expected.past_key_values
        )
        torch.testing.assert_close(
            (logits, delta), (expected.logits, expected_delta), atol=0, rtol=0
        )
