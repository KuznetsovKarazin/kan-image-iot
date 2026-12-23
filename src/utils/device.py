"""
Device selection helpers shared by training and analysis scripts.
"""

import torch


def resolve_device(device_arg=None, gpu_index=0, verbose=True):
    """
    Resolve a CLI ``--device`` value to a ``torch.device``.

    Args:
        device_arg: None, 'auto', 'cpu', 'cuda' or an explicit 'cuda:N'.
            None and 'auto' pick CUDA when available, otherwise CPU.
        gpu_index: GPU index used for plain 'cuda' on multi-GPU machines.
        verbose: Print a short note about the selection.

    Returns:
        torch.device
    """
    name = (device_arg or 'auto').strip().lower()

    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'

    if name.startswith('cuda') and not torch.cuda.is_available():
        if verbose:
            print(f"Warning: device '{device_arg}' requested but CUDA is not available. Using CPU.")
        return torch.device('cpu')

    if name == 'cuda':
        count = torch.cuda.device_count()
        idx = gpu_index if gpu_index is not None and 0 <= gpu_index < count else 0
        if count > 1 and verbose:
            print(f'Multiple GPUs detected. Using GPU {idx}: {torch.cuda.get_device_name(idx)}')
        return torch.device(f'cuda:{idx}')

    return torch.device(name)
