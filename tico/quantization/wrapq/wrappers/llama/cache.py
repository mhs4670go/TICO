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

"""Read HF cache layouts and legacy KV pairs without changing their storage."""

from dataclasses import dataclass
from typing import Any

import torch
from transformers.cache_utils import Cache, DynamicCache

LayerKV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class LayerCacheView:
    """One layer before the current forward, borrowing the original tensors."""

    pair: LayerKV | None = None
    seen_length: int = 0
    capacity: int | None = None
    is_sliding: bool = False

    @property
    def allocated_length(self) -> int:
        return 0 if self.pair is None else self.pair[0].size(2)

    @property
    def retained_length(self) -> int:
        """Keys available to attention, excluding padding and evicted positions."""
        return min(self.seen_length, self.allocated_length)

    def visible_kv(self) -> LayerKV | None:
        if self.pair is None or self.retained_length == 0:
            return None
        if self.retained_length == self.allocated_length:
            return self.pair
        k, v = self.pair
        return k[..., : self.retained_length, :], v[..., : self.retained_length, :]

    def validate(self, layer_idx: int, append_length: int) -> None:
        allocated = self.allocated_length
        if self.seen_length < 0 or (
            self.seen_length > allocated and (not self.is_sliding or self.pair is None)
        ):
            raise ValueError(
                f"Llama cache layer {layer_idx} has occupied length {self.seen_length} "
                f"outside its allocation of {allocated}."
            )
        if self.capacity is None:
            return
        if self.is_sliding:
            # A roll/copy needs the full physical window even after eviction.
            if self.pair is not None and allocated != self.capacity:
                raise ValueError(
                    f"Llama cache layer {layer_idx} has allocation {allocated} "
                    f"for a static sliding window of {self.capacity}."
                )
            return
        limit = self.capacity if self.pair is None else min(self.capacity, allocated)
        if append_length and self.seen_length + append_length > limit:
            raise ValueError(
                f"Llama cache layer {layer_idx} needs {self.seen_length + append_length} "
                f"positions but has capacity {limit}."
            )


def raw_layer_kv(cache: Cache, layer_idx: int) -> tuple[Any, Any] | None:
    """Read the raw layer allocation without slicing or modifying the cache."""
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        if layer_idx >= len(key_cache) and layer_idx >= len(value_cache):
            return None
        if layer_idx >= len(key_cache) or layer_idx >= len(value_cache):
            raise ValueError("Llama cache requires both key and value tensors.")
        return key_cache[layer_idx], value_cache[layer_idx]

    layers = getattr(cache, "layers", None)
    if layers is not None:
        if layer_idx >= len(layers):
            return None

        layer_cache = layers[layer_idx]
        if layer_cache is None:
            raise ValueError(f"Llama cache layer {layer_idx} has no storage slot.")
        if isinstance(layer_cache, (list, tuple)) and len(layer_cache) >= 2:
            return layer_cache[0], layer_cache[1]

        for k_name, v_name in (
            ("keys", "values"),
            ("key", "value"),
            ("k", "v"),
        ):
            if hasattr(layer_cache, k_name) and hasattr(layer_cache, v_name):
                k, v = getattr(layer_cache, k_name), getattr(layer_cache, v_name)
                if getattr(layer_cache, "is_initialized", False) and (
                    k is None or v is None
                ):
                    raise ValueError(
                        f"Llama cache layer {layer_idx} is initialized without both buffers."
                    )
                return k, v

    # Older HF cache implementations expose indexing or legacy conversion.
    try:
        layer_cache = cache[layer_idx]  # type: ignore[index]
    except (TypeError, KeyError, IndexError, NotImplementedError):
        layer_cache = None

    if isinstance(layer_cache, tuple) and len(layer_cache) >= 2:
        return layer_cache[0], layer_cache[1]

    to_legacy_cache = getattr(cache, "to_legacy_cache", None)
    if callable(to_legacy_cache):
        legacy_cache = to_legacy_cache()
        if legacy_cache is None or layer_idx >= len(legacy_cache):
            return None
        layer_cache = legacy_cache[layer_idx]
        if layer_cache is None:
            return None
        if isinstance(layer_cache, tuple) and len(layer_cache) >= 2:
            return layer_cache[0], layer_cache[1]

    raise RuntimeError(
        "Unsupported Cache layout. "
        f"type={type(cache)}, layer_idx={layer_idx}, "
        f"has_key_cache={hasattr(cache, 'key_cache')}, "
        f"has_value_cache={hasattr(cache, 'value_cache')}, "
        f"has_layers={hasattr(cache, 'layers')}, "
        f"has_to_legacy_cache={hasattr(cache, 'to_legacy_cache')}"
    )


def _validated_pair(
    pair: tuple[Any, Any] | None,
    *,
    dynamic: bool,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> LayerKV | None:
    if pair is None:
        return None
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError("Llama cache must contain exactly a key and a value.")
    k, v = pair
    if k is None and v is None:
        return None
    # DynamicCache reserves skipped slots with paired empty lists on older
    # versions and flat empty tensors after early initialization on newer ones.
    if dynamic and isinstance(k, list) and isinstance(v, list) and not k and not v:
        return None
    if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
        raise ValueError("Llama cache requires both key and value tensors.")
    if dynamic and k.shape == v.shape == (0,):
        return None
    if (
        k.ndim != 4
        or v.shape != k.shape
        or k.size(0) != batch_size
        or k.size(1) != num_kv_heads
        or k.size(3) != head_dim
    ):
        raise ValueError(
            "Llama cache key and value must have matching shapes "
            f"({batch_size}, {num_kv_heads}, past_length, {head_dim}), "
            f"got {tuple(k.shape)} and {tuple(v.shape)}."
        )
    return k, v


def _read_length(getter, layer_idx: int):
    try:
        return getter(layer_idx)
    except TypeError:
        # Older HF versions use a single length for all layers.
        return getter()


def read_layer_cache(
    source: Cache | LayerKV | None,
    *,
    layer_idx: int | None,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    append_length: int = 0,
) -> LayerCacheView:
    """Validate storage before consulting any length derived from that storage."""
    if isinstance(source, Cache):
        if layer_idx is None:
            raise RuntimeError(
                "layer_idx must be set to extract per-layer KV from an HF Cache."
            )
        raw = raw_layer_kv(source, layer_idx)
    else:
        raw = source
    dynamic = isinstance(source, DynamicCache)
    pair = _validated_pair(
        raw,
        dynamic=dynamic,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    if not isinstance(source, Cache):
        return LayerCacheView(pair, pair[0].size(2) if pair is not None else 0)

    assert layer_idx is not None
    layers = getattr(source, "layers", None)
    if layers is not None and layer_idx >= len(layers):
        if (
            append_length
            and getattr(source, "layer_class_to_replicate", None) is None
            and not callable(getattr(source, "append_new_layers", None))
        ):
            raise ValueError(f"Llama cache has no writable slot for layer {layer_idx}.")
        return LayerCacheView()

    layer = None if layers is None else layers[layer_idx]
    seen = int(_read_length(source.get_seq_length, layer_idx))
    sliding = getattr(layer, "is_sliding", False)
    capacity = None
    if not dynamic:
        get_limit = getattr(source, "get_max_length", None)
        if get_limit is None:
            get_limit = getattr(source, "get_max_cache_shape", None)
        limit = _read_length(get_limit, layer_idx) if callable(get_limit) else None
        if limit is not None and limit >= 0:
            capacity = int(limit)
    view = LayerCacheView(pair, seen, capacity, sliding)
    view.validate(layer_idx, append_length)
    return view
