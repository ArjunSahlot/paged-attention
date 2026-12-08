import ctypes
from collections.abc import Callable, Iterator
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


@dataclass(frozen=True)
class _RequestOperations:
    append_token: Callable[..., int]
    sequence_length: Callable[..., int]
    copy_block_table: Callable[..., int]
    release: Callable[..., int | None]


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
        self._request_operations = _RequestOperations(
            append_token=self._bind("qwen_decode_append_token", [ctypes.c_void_p]),
            sequence_length=self._bind("qwen_decode_sequence_length", [ctypes.c_void_p]),
            copy_block_table=self._bind(
                "qwen_decode_copy_block_table", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            ),
            release=self._destroy_request,
        )

    @contextmanager
    def request(self, num_blocks: int, block_size: int) -> Iterator["DecodeRequest"]:
        handle = ctypes.c_void_p(self._create_request(num_blocks, block_size))
        if not handle:
            raise RuntimeError("BlockManager could not create a decode request")
        try:
            yield DecodeRequest(self._request_operations, handle, num_blocks)
        finally:
            if handle:
                self._destroy_request(handle)
                handle.value = None

    @contextmanager
    def manager(self, page_count: int, page_size: int) -> Iterator["_DecodeManager"]:
        """Open a BlockManager for a shared set of layer pools."""
        manager = _DecodeManager(self, page_count, page_size)
        try:
            yield manager
        finally:
            manager.close()

    def decode(self, query, lengths, cache, sequence_length):
        output = torch.empty_like(query)
        args = _AttentionArgs.from_tensors(query, lengths, cache, output, sequence_length)
        self._check(self._decode(ctypes.byref(args)), "Launching paged decode attention")
        return output


class DecodeRequest:
    def __init__(
        self,
        operations: _RequestOperations,
        handle: ctypes.c_void_p,
        num_blocks: int,
        request_id: int | None = None,
    ):
        self._operations = operations
        self._handle = handle
        self._request_id = request_id
        self._blocks = (ctypes.c_int * num_blocks)()
        self._released = False

    def _native_args(self) -> tuple:
        if self._released or not self._handle:
            raise RuntimeError("The decode request is closed")
        if self._request_id is None:
            return (self._handle,)
        return (self._handle, self._request_id)

    def append_token(self) -> int:
        slot = self._operations.append_token(*self._native_args())
        if slot < 0:
            raise RuntimeError("BlockManager could not append a decode token")
        return slot

    def sequence_length(self) -> int:
        length = self._operations.sequence_length(*self._native_args())
        if length < 0:
            raise RuntimeError("BlockManager could not read the decode sequence length")
        return length

    def block_table(self) -> list[int]:
        count = self._operations.copy_block_table(*self._native_args(), self._blocks, len(self._blocks))
        if count < 0:
            raise RuntimeError("BlockManager could not read the decode block table")
        return self._blocks[:count]

    def free(self) -> None:
        if self._released:
            return
        if self._operations.release(*self._native_args()):
            raise RuntimeError("BlockManager could not free the decode request")
        self._released = True
        if self._request_id is None:
            self._handle.value = None


class _DecodeManager:
    def __init__(self, bridge: CudaDecodeBridge, num_blocks: int, block_size: int):
        if num_blocks <= 0 or block_size <= 0 or num_blocks * block_size >= 2**31:
            raise ValueError("The shared pool must fit a positive number of int32 token slots")

        # Bind on demand so a legacy benchmark library still supports single-request decode.
        create = bridge._bind("qwen_decode_create_manager", [ctypes.c_int, ctypes.c_int], ctypes.c_void_p)
        self._destroy = bridge._bind("qwen_decode_destroy_manager", [ctypes.c_void_p], None)
        self._add_request = bridge._bind("qwen_decode_manager_add_request", [ctypes.c_void_p])
        self._free_blocks = bridge._bind("qwen_decode_manager_free_blocks", [ctypes.c_void_p])
        request_args = [ctypes.c_void_p, ctypes.c_int]
        self._request_operations = _RequestOperations(
            append_token=bridge._bind("qwen_decode_manager_append_token", request_args),
            sequence_length=bridge._bind("qwen_decode_manager_sequence_length", request_args),
            copy_block_table=bridge._bind(
                "qwen_decode_manager_copy_block_table", [*request_args, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            ),
            release=bridge._bind("qwen_decode_manager_free_request", request_args),
        )
        self._num_blocks = num_blocks
        self._handle = ctypes.c_void_p(create(num_blocks, block_size))
        if not self._handle:
            raise RuntimeError("BlockManager could not create a shared pool")

    def _active_handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("The shared decode pool is closed")
        return self._handle

    def add_request(self) -> DecodeRequest:
        handle = self._active_handle()
        request_id = self._add_request(handle)
        if request_id < 0:
            raise RuntimeError("BlockManager could not add a request to the shared pool")
        try:
            return DecodeRequest(self._request_operations, handle, self._num_blocks, request_id)
        except BaseException:
            self._request_operations.release(handle, request_id)
            raise

    def free_blocks(self) -> int:
        count = self._free_blocks(self._active_handle())
        if count < 0:
            raise RuntimeError("BlockManager could not read the number of free blocks")
        return count

    def close(self) -> None:
        if self._handle:
            self._destroy(self._handle)
            self._handle.value = None
