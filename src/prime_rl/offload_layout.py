"""Restore saved activations with the layout expected by compiled backward."""
import torch


def restore_offloaded_tensor(cpu_tensor, strides, device):
    if tuple(cpu_tensor.stride()) == tuple(strides):
        return cpu_tensor.to(device, non_blocking=True)
    restored = torch.empty_strided(
        cpu_tensor.shape, strides, dtype=cpu_tensor.dtype, device=device
    )
    # Expanded dimensions alias the same element; copy each element once.
    unique = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in strides)
    restored[unique].copy_(cpu_tensor[unique], non_blocking=True)
    return restored
