"""The MOSS-Audio network written for Apple's MLX, which is several times faster than PyTorch there.

Same weights and same arithmetic (bfloat16), with the language half in 8 bits when asked.
The attribute names follow the weight file, so do not rename them.

Ported to MLX from MOSS-Audio (OpenMOSS team, as published by LAION), Apache-2.0; modified.
The original is moss_audio/modeling_moss_audio.py and the licence text moss_audio/LICENSE.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

# MLX keeps every freed buffer unless told otherwise; that grew to tens of GB in long runs.
CACHE_LIMIT = 2 << 30
AUDIO_TOKEN = 151654
ENCODER_WINDOW = 400  # mel frames, 4 s; each window is encoded on its own, as in the original


class EncoderLayer(nn.Module):
    def __init__(self, width: int = 1280, heads: int = 20, hidden: int = 5120):
        super().__init__()
        self.h = heads
        self.self_attn = {
            "q_proj": nn.Linear(width, width),
            "k_proj": nn.Linear(width, width, bias=False),
            "v_proj": nn.Linear(width, width),
            "out_proj": nn.Linear(width, width),
        }
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        self.final_layer_norm = nn.LayerNorm(width)

    def __call__(self, x, mask):
        normed = self.self_attn_layer_norm(x)
        batch, steps, width = normed.shape
        attention = self.self_attn

        def heads(z):
            return z.reshape(batch, steps, self.h, -1).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(
            heads(attention["q_proj"](normed)),
            heads(attention["k_proj"](normed)),
            heads(attention["v_proj"](normed)),
            scale=(width // self.h) ** -0.5,
            mask=mask,
        )
        x = x + attention["out_proj"](out.transpose(0, 2, 1, 3).reshape(batch, steps, width))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class Encoder(nn.Module):
    TAPS = (8, 16, 24)  # layers whose output also goes into the language model

    def __init__(self, depth: int = 32, width: int = 1280, channels: int = 480):
        super().__init__()
        kernel = {"kernel_size": 3, "stride": 2, "padding": 1}
        self.conv1 = nn.Conv2d(1, channels, **kernel)
        self.conv2 = nn.Conv2d(channels, channels, **kernel)
        self.conv3 = nn.Conv2d(channels, channels, **kernel)
        self.stem_proj = nn.Linear(channels * 16, width)
        self.layers = [EncoderLayer() for _ in range(depth)]
        self.layer_norm = nn.LayerNorm(width)
        self.d = width

    def __call__(self, mel):
        """mel [128, T] of one clip -> (tokens [n, width], three deeper taps)."""
        frames = mel.shape[1]
        count = -(-frames // ENCODER_WINDOW)
        x = mx.pad(mel, [(0, 0), (0, count * ENCODER_WINDOW - frames)])
        x = x.reshape(128, count, ENCODER_WINDOW).transpose(1, 0, 2)[..., None]
        x = nn.gelu(self.conv3(nn.gelu(self.conv2(nn.gelu(self.conv1(x))))))
        x = x.transpose(0, 2, 3, 1).reshape(count, 50, -1)
        x = self.stem_proj(x)
        x = x + self._positions().astype(x.dtype)
        last = frames - (count - 1) * ENCODER_WINDOW
        for _ in range(3):  # the three strided convolutions
            last = (last - 1) // 2 + 1
        lengths = mx.array([50] * (count - 1) + [last])
        mask = (mx.arange(50)[None] < lengths[:, None])[:, None, None, :]
        taps = []
        for number, layer in enumerate(self.layers):
            x = layer(x, mask)
            if number in self.TAPS:
                taps.append(x)

        def cut(z):
            return z.reshape(count * 50, -1)[: (count - 1) * 50 + last]

        return cut(self.layer_norm(x)), [cut(tap) for tap in taps]

    def _positions(self):
        half = self.d // 2
        inverse = mx.exp(-math.log(10000) / (half - 1) * mx.arange(half))
        angles = mx.arange(50)[:, None] * inverse[None]
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], 1)


class Gated(nn.Module):
    def __init__(self, inputs: int, hidden: int, outputs: int):
        super().__init__()
        self.gate_proj = nn.Linear(inputs, hidden, bias=False)
        self.up_proj = nn.Linear(inputs, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, outputs, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    """A cache is [keys, values, how many steps are filled]."""

    def __init__(self, width: int = 4096, heads: int = 32, kv_heads: int = 8, head: int = 128):
        super().__init__()
        self.h, self.kv = heads, kv_heads
        self.q_proj = nn.Linear(width, heads * head, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * head, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * head, bias=False)
        self.o_proj = nn.Linear(heads * head, width, bias=False)
        self.q_norm = nn.RMSNorm(head, eps=1e-6)
        self.k_norm = nn.RMSNorm(head, eps=1e-6)

    def __call__(self, x, mask, cache):
        batch, steps, _ = x.shape
        offset = cache[2]

        def split(z, heads):
            return z.reshape(batch, steps, heads, -1)

        def rotate(z):
            return mx.fast.rope(z, 128, traditional=False, base=1e6, scale=1.0, offset=offset)

        q = rotate(self.q_norm(split(self.q_proj(x), self.h)).transpose(0, 2, 1, 3))
        k = rotate(self.k_norm(split(self.k_proj(x), self.kv)).transpose(0, 2, 1, 3))
        v = split(self.v_proj(x), self.kv).transpose(0, 2, 1, 3)
        if cache[0] is None or offset + steps > cache[0].shape[2]:
            room = mx.zeros((batch, self.kv, 256 + steps, 128), k.dtype)  # grow in blocks
            cache[0] = (
                room if cache[0] is None else mx.concatenate([cache[0][:, :, :offset], room], 2)
            )
            cache[1] = (
                mx.zeros_like(room)
                if cache[1] is None
                else mx.concatenate([cache[1][:, :, :offset], room], 2)
            )
        end = offset + steps
        cache[0][:, :, offset:end] = k
        cache[1][:, :, offset:end] = v
        cache[2] = end
        y = mx.fast.scaled_dot_product_attention(
            q, cache[0][:, :, :end], cache[1][:, :, :end], scale=128**-0.5, mask=mask
        )
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(batch, steps, -1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = Gated(4096, 12288, 4096)
        self.input_layernorm = nn.RMSNorm(4096, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(4096, eps=1e-6)

    def __call__(self, x, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class LanguageModel(nn.Module):
    def __init__(self, depth: int = 36):
        super().__init__()
        self.embed_tokens = nn.Embedding(151936, 4096)
        self.layers = [Block() for _ in range(depth)]
        self.norm = nn.RMSNorm(4096, eps=1e-6)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_encoder = Encoder()
        self.language_model = LanguageModel()
        self.audio_adapter = Gated(1280, 8192, 4096)
        self.deepstack_audio_merger_list = [Gated(1280, 8192, 4096) for _ in range(3)]
        self.lm_head = nn.Linear(4096, 151936, bias=False)

    def step(self, hidden, mask, caches, deep=None):
        """Run the language layers and return the scores for the last position only."""
        for number, (layer, cache) in enumerate(
            zip(self.language_model.layers, caches, strict=True)
        ):
            hidden = layer(hidden, mask, cache)
            if deep is not None and number < 3:
                hidden = hidden + deep[number]
        return self.lm_head(self.language_model.norm(hidden[:, -1:]))[:, 0]

    def start(self, ids, mask, mels):
        """ids, mask [batch, T] left-padded; mels = one list of mel arrays per row.

        Returns the last position's scores and the cache.
        """
        batch, steps = ids.shape
        embedded = self.language_model.embed_tokens(mx.array(ids))
        dtype = embedded.dtype
        rows = [
            self._row_with_audio(ids[row], embedded[row], mels[row], dtype) for row in range(batch)
        ]
        hidden = mx.stack([row[0] for row in rows])
        deep = [mx.stack([row[1][i] for row in rows]) for i in range(3)]
        caches = [[None, None, 0] for _ in self.language_model.layers]
        real = mx.array(mask.astype(bool))
        causal = mx.tril(mx.ones((steps, steps), dtype=mx.bool_))
        itself = mx.eye(steps, dtype=mx.bool_)[None, None]  # padding rows attend to themselves
        allowed = causal[None, None] & (real[:, None, None, :] | itself)
        return self.step(hidden, allowed, caches, deep), caches

    def _row_with_audio(self, ids, embedded, mels, dtype):
        """Put the encoded sound where the audio tokens are."""
        if not mels:
            return embedded, [mx.zeros_like(embedded)] * 3
        encoded = [self.audio_encoder(mel) for mel in mels]
        where = mx.array(np.flatnonzero(ids == AUDIO_TOKEN))
        tokens = mx.concatenate([e[0] for e in encoded])
        embedded[where] = self.audio_adapter(tokens).astype(dtype)
        deep = []
        for i in range(3):
            extra = mx.zeros_like(embedded)
            tap = mx.concatenate([e[1][i] for e in encoded])
            extra[where] = self.deepstack_audio_merger_list[i](tap).astype(dtype)
            deep.append(extra)
        mx.eval(embedded, deep)
        return embedded, deep

    def generate(self, ids, mask, mels, max_new, eos=(151645, 151643), temp=0.0, rep=1.0):
        """Write up to max_new tokens per row. temp=0 takes the likeliest each time."""
        scores, caches = self.start(ids, mask, mels)
        batch, steps = ids.shape
        full = mx.array(np.concatenate([mask.astype(bool), np.ones((batch, max_new), bool)], 1))
        no_padding = mask.all()

        def pick(scores, seen):
            if rep != 1.0 and seen is not None:
                taken = mx.take_along_axis(scores, seen, 1)
                taken = mx.where(taken > 0, taken / rep, taken * rep)
                scores = mx.put_along_axis(scores, seen, taken, 1)
            if temp == 0:
                return mx.argmax(scores, -1)
            return mx.random.categorical(scores.astype(mx.float32) / temp)

        token = pick(scores, None)
        mx.async_eval(token)
        history = [token]
        output = []
        done = np.zeros(batch, bool)
        for n in range(max_new):
            upcoming = None
            if n + 1 < max_new:  # start the next one while this one is read
                length = steps + n + 1
                allowed = None if no_padding else full[:, None, None, :length]
                embedded = self.language_model.embed_tokens(token)[:, None]
                seen = mx.stack(history, 1) if rep != 1.0 else None
                upcoming = pick(self.step(embedded, allowed, caches), seen)
                mx.async_eval(upcoming)
                history.append(upcoming)
            values = np.array(token)
            output.append(np.where(done, eos[1], values))
            done |= np.isin(values, eos)
            if done.all() or upcoming is None:
                break
            token = upcoming
        mx.clear_cache()
        return np.stack(output, 1)


def load(path: Path, bits: int | None = None, packed: Path | None = None) -> Net:
    """Load the weights. With bits, a packed copy is written to `packed` the first time."""
    mx.set_cache_limit(CACHE_LIMIT)
    net = Net()
    if bits and packed and packed.exists():
        nn.quantize(net.language_model, group_size=64, bits=bits)
        net.load_weights(str(packed), strict=True)
        mx.eval(net.parameters())
        return net
    weights = {}
    for file in sorted(Path(path).glob("model-*.safetensors")):
        weights.update(mx.load(str(file)))
    weights = {  # PyTorch keeps convolution weights channels-first, MLX channels-last
        name: value.transpose(0, 2, 3, 1) if ".conv" in name and value.ndim == 4 else value
        for name, value in weights.items()
    }
    net.load_weights(list(weights.items()), strict=True)
    if bits:
        nn.quantize(net.language_model, group_size=64, bits=bits)
    mx.eval(net.parameters())
    if bits and packed:
        packed.parent.mkdir(parents=True, exist_ok=True)
        partial = packed.with_name("part-" + packed.name)
        mx.save_safetensors(str(partial), dict(tree_flatten(net.parameters())))
        partial.replace(packed)
    return net
