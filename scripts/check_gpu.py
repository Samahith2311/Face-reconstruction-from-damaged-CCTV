"""Print the PyTorch version, CUDA availability and GPU name."""

import sys

import torch

available = torch.cuda.is_available()
print(f"torch version : {torch.__version__}")
print(f"CUDA available: {available}")
print(f"GPU name      : {torch.cuda.get_device_name(0) if available else 'none'}")
sys.exit(0 if available else 1)
