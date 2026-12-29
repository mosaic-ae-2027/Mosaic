"""Page-aligned backing for the fixed SGLang token allocator domain."""
from __future__ import annotations


def virtual_buffer_bytes(*, requested_num_tokens: int, bytes_per_token: int,
                         tensor_page_bytes: int, device_bytes: int,
                         num_layers: int, num_kv_buffers: int) -> int:
    """Cover all addressable tokens, including the caller's null-token padding.

    The PageAllocator's immutable maximum is derived from the original token
    count. Reserving an entire GPU for every colocated model adds inaccessible
    aliases; it does not increase that maximum. Round UP so the final token and
    every physical page reachable by that allocator remain representable.
    """
    values = (requested_num_tokens, bytes_per_token, tensor_page_bytes,
              device_bytes, num_layers, num_kv_buffers)
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in values):
        raise ValueError("KV virtual geometry values must be positive integers")
    required = requested_num_tokens * bytes_per_token
    aligned = ((required + tensor_page_bytes - 1) // tensor_page_bytes) * tensor_page_bytes
    available = device_bytes // (num_layers * num_kv_buffers)
    if aligned > available:
        raise ValueError(
            f"requested KV virtual domain exceeds device capacity: "
            f"required_per_buffer={aligned}, available_per_buffer={available}"
        )
    return aligned
