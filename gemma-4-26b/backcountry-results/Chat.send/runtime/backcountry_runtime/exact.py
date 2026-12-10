"""Exact tensor comparison, including signed zeros and NaN payloads."""
import mlx.core as mx


def bitwise_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    # flatten handles scalars; contiguous permits byte views of strided tensors.
    with on_device_for(a):
        return bool(mx.array_equal(mx.contiguous(a.reshape(-1)).view(mx.uint8),
                                   mx.contiguous(b.reshape(-1)).view(mx.uint8)).item())


def on_device_for(*arrays):
    """Where work on these arrays can run: the CPU for float64 (a Python float in a result, kept
    whole), which the GPU does not support; the default device for everything else."""
    import contextlib
    return mx.stream(mx.cpu) if any(a.dtype == mx.float64 for a in arrays) else contextlib.nullcontext()
