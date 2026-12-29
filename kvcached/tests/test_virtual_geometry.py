import pytest
from kvcached.integration.sglang.virtual_geometry import virtual_buffer_bytes


@pytest.mark.parametrize("tokens,layers", [(675840, 64), (1200128, 36)])
def test_hybrid_maximum_and_null_padding_remain_addressable(tokens, layers):
    page = 2**21
    cell = 512
    backing = virtual_buffer_bytes(requested_num_tokens=tokens + 1,
        bytes_per_token=cell, tensor_page_bytes=page, device_bytes=80 * 2**30,
        num_layers=layers, num_kv_buffers=2)
    original_domain_pages = (tokens + 1) * cell // page
    # The final byte of every reachable page and the padded null-token shape
    # are in bounds; the allocator domain retains every original page.
    assert original_domain_pages * page <= backing
    assert (tokens + 1) * cell <= backing
    assert backing < (tokens + 1) * cell + page
    assert original_domain_pages * page * layers * 2 >= 41 * 2**30
    assert backing * layers * 2 < 42 * 2**30


def test_aligned_exact_endpoint_has_no_extra_page():
    assert virtual_buffer_bytes(requested_num_tokens=4096, bytes_per_token=512,
        tensor_page_bytes=2**21, device_bytes=2**30, num_layers=4,
        num_kv_buffers=2) == 2**21


def test_impossible_domain_fails_before_native_pointer_creation():
    with pytest.raises(ValueError, match="exceeds device capacity"):
        virtual_buffer_bytes(requested_num_tokens=4097, bytes_per_token=512,
            tensor_page_bytes=2**21, device_bytes=2**21, num_layers=1,
            num_kv_buffers=1)
