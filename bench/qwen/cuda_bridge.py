import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class ReplayCache:
    keys: torch.Tensor
    values: torch.Tensor
    block_tables: torch.Tensor | None = None
    block_size: int = 0


class _AttentionArgs(ctypes.Structure):
    # Keep this layout in sync with QwenReplayAttention in replay_bridge.cu.
    _fields_ = [
        ("query", ctypes.c_void_p),
        ("keys", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("sequence_lengths", ctypes.c_void_p),
        ("block_tables", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("batch_size", ctypes.c_int),
        ("max_sequence_length", ctypes.c_int),
        ("block_size", ctypes.c_int),
        ("num_heads", ctypes.c_int),
        ("head_dim", ctypes.c_int),
    ]

    @classmethod
    def from_tensors(cls, query, lengths, cache, output, max_sequence_length):
        batch_size, num_heads, head_dim = query.shape
        return cls(
            query=query.data_ptr(),
            keys=cache.keys.data_ptr(),
            values=cache.values.data_ptr(),
            sequence_lengths=lengths.data_ptr(),
            block_tables=None if cache.block_tables is None else cache.block_tables.data_ptr(),
            output=output.data_ptr(),
            batch_size=batch_size,
            max_sequence_length=max_sequence_length,
            block_size=cache.block_size,
            num_heads=num_heads,
            head_dim=head_dim,
        )


_KV_WRITE_ARGS = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3


class CudaReplayBridge:
    """Calls the benchmark library from PyTorch's CUDA default stream."""

    def __init__(self, library_path: Path):
        self._library = ctypes.CDLL(str(library_path.resolve()))
        self._attention = self._bind(
            "qwen_replay_attention", [ctypes.POINTER(_AttentionArgs), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        )
        self._write_kv = self._bind("qwen_replay_write_kv", _KV_WRITE_ARGS)
        self._error_string = self._bind("qwen_replay_cuda_error", [ctypes.c_int], ctypes.c_char_p)

    def _bind(self, name, argtypes, restype=ctypes.c_int):
        function = getattr(self._library, name)
        function.argtypes = argtypes
        function.restype = restype
        return function

    def _check(self, status: int, operation: str):
        if status:
            raise RuntimeError(f"{operation} failed: {self._error_string(status).decode()}")

    def write_kv(self, keys: torch.Tensor, values: torch.Tensor, slots: torch.Tensor, pool: ReplayCache):
        num_tokens, num_heads, head_dim = keys.shape
        status = self._write_kv(
            keys.data_ptr(), values.data_ptr(), slots.data_ptr(), pool.keys.data_ptr(), pool.values.data_ptr(),
            num_tokens, num_heads, head_dim,
        )
        self._check(status, "Writing paged KV")

    def attention(
        self,
        query: torch.Tensor,
        lengths: torch.Tensor,
        cache: ReplayCache,
        output: torch.Tensor,
        *,
        max_sequence_length: int,
        launches: int = 1,
    ) -> float:
        args = _AttentionArgs.from_tensors(query, lengths, cache, output, max_sequence_length)
        elapsed_ms = ctypes.c_float()
        status = self._attention(ctypes.byref(args), launches, ctypes.byref(elapsed_ms))
        self._check(status, "Replaying attention")
        return elapsed_ms.value
