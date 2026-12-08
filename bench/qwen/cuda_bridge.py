import ctypes
from contextlib import contextmanager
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


class CudaDecodeBridge(CudaReplayBridge):
    """Enqueues live decode operations on the same default stream as PyTorch."""

    def __init__(self, library_path: Path):
        super().__init__(library_path)
        self._write_kv = self._bind("qwen_decode_write_kv", _KV_WRITE_ARGS)
        self._decode = self._bind("qwen_decode_attention", [ctypes.POINTER(_AttentionArgs)])
        self._create_request = self._bind("qwen_decode_create_request", [ctypes.c_int, ctypes.c_int], ctypes.c_void_p)
        self._destroy_request = self._bind("qwen_decode_destroy_request", [ctypes.c_void_p], None)
        self._append_token = self._bind("qwen_decode_append_token", [ctypes.c_void_p])
        self._sequence_length = self._bind("qwen_decode_sequence_length", [ctypes.c_void_p])
        self._copy_block_table = self._bind(
            "qwen_decode_copy_block_table", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        )

    @contextmanager
    def request(self, num_blocks: int, block_size: int):
        handle = self._create_request(num_blocks, block_size)
        if not handle:
            raise RuntimeError("BlockManager could not create a decode request")
        try:
            yield _DecodeRequest(self, handle, num_blocks)
        finally:
            self._destroy_request(handle)

    def decode(self, query, lengths, cache, sequence_length):
        output = torch.empty_like(query)
        args = _AttentionArgs.from_tensors(query, lengths, cache, output, sequence_length)
        self._check(self._decode(ctypes.byref(args)), "Launching paged decode attention")
        return output


class _DecodeRequest:
    def __init__(self, bridge: CudaDecodeBridge, handle: int, num_blocks: int):
        self._bridge = bridge
        self._handle = handle
        self._blocks = (ctypes.c_int * num_blocks)()

    def append_token(self) -> int:
        slot = self._bridge._append_token(self._handle)
        if slot < 0:
            raise RuntimeError("BlockManager could not append a decode token")
        return slot

    def sequence_length(self) -> int:
        length = self._bridge._sequence_length(self._handle)
        if length < 0:
            raise RuntimeError("BlockManager could not read the decode sequence length")
        return length

    def block_table(self) -> list[int]:
        count = self._bridge._copy_block_table(self._handle, self._blocks, len(self._blocks))
        if count < 0:
            raise RuntimeError("BlockManager could not read the decode block table")
        return self._blocks[:count]
