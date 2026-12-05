"""GFPGAN v1.4 and CodeFormer, built from the authors' own architecture files in third_party/.

Their packages need ``basicsr``, which does not import with current torchvision. Only the network
definitions are needed here, and those use ``basicsr`` for a registry, a logger and weight
initialisation. So small stand-ins are registered and the architecture files are loaded directly;
nothing else from either repository runs. ``scripts/download_models.py`` fetches code and weights.

Licences: CodeFormer is S-Lab License 1.0 (NON-COMMERCIAL). GFPGAN is Apache-2.0 except for the
third-party components its LICENSE lists.
"""

import importlib
import importlib.util
import logging
import sys
import types
from pathlib import Path

import numpy as np

from forensiface.detect.detector import PROJECT_ROOT
from forensiface.restore import check_crop

THIRD_PARTY = PROJECT_ROOT / "third_party"
# repository: (url, the commit this project was run with)
REPOS = {
    "CodeFormer": ("https://github.com/sczhou/CodeFormer.git",
                   "b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b"),
    "GFPGAN": ("https://github.com/TencentARC/GFPGAN.git",
               "7552a7791caad982045a7bbe5634bbf1cd5c8679"),
}
# name: (path, url, SHA-256 of the file this project was run with)
WEIGHTS = {
    "gfpgan": (
        PROJECT_ROOT / "models" / "restore" / "GFPGANv1.4.pth",
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"),
    "codeformer": (
        PROJECT_ROOT / "models" / "restore" / "codeformer.pth",
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"),
    "alexnet": (  # the backbone of LPIPS; its linear weights ship inside the lpips package
        PROJECT_ROOT / "models" / "torch_hub" / "checkpoints" / "alexnet-owt-7be5be79.pth",
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"),
}


def missing() -> list[str]:
    """What download_models.py still has to fetch."""
    absent = [str(path) for path, _, _ in WEIGHTS.values() if not path.is_file()]
    return absent + [str(THIRD_PARTY / name) for name in REPOS
                     if not (THIRD_PARTY / name).is_dir()]


class _Registry:
    def register(self):
        return lambda cls: cls


def _module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def _load_file(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _architectures() -> tuple[type, type]:
    """(CodeFormer, GFPGANv1Clean) network classes."""
    _module("basicsr", __path__=[])
    _module("basicsr.utils", get_root_logger=lambda *a, **k: logging.getLogger("basicsr"))
    _module("basicsr.utils.registry", ARCH_REGISTRY=_Registry())
    _module("basicsr.archs", __path__=[])
    # a no-op: every parameter is then overwritten by a strict checkpoint load
    _module("basicsr.archs.arch_util", default_init_weights=lambda *a, **k: None)
    codeformer = THIRD_PARTY / "CodeFormer" / "basicsr" / "archs"
    _load_file("basicsr.archs.vqgan_arch", codeformer / "vqgan_arch.py")
    codeformer_arch = _load_file("basicsr.archs.codeformer_arch",
                                 codeformer / "codeformer_arch.py")
    _module("gfpgan_clean", __path__=[str(THIRD_PARTY / "GFPGAN" / "gfpgan" / "archs")])
    gfpgan_arch = importlib.import_module("gfpgan_clean.gfpganv1_clean_arch")
    return codeformer_arch.CodeFormer, gfpgan_arch.GFPGANv1Clean


class _NetworkRestorer:
    """Shared pre- and post-processing: RGB in [-1, 1], as both official inference scripts do."""

    def __init__(self, network, checkpoint: Path, device: str | None = None):
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["params_ema"]
        network.load_state_dict(state, strict=True)
        self._network = network.eval().to(self.device)

    def restore(self, img_bgr_512: np.ndarray) -> np.ndarray:
        torch = self._torch
        rgb = check_crop(img_bgr_512)[:, :, ::-1].copy()
        torch.manual_seed(0)  # GFPGAN draws noise at inference
        with torch.no_grad():
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 127.5 - 1
            y = (self._forward(x).clamp(-1, 1) + 1) * 127.5
        return y[0].round().byte().permute(1, 2, 0).cpu().numpy()[:, :, ::-1].copy()


class GFPGAN(_NetworkRestorer):
    name = "gfpgan_v1.4"

    def __init__(self, device: str | None = None):
        _, network = _architectures()
        super().__init__(network(
            out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
            fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1,
            sft_half=True), WEIGHTS["gfpgan"][0], device)

    def _forward(self, x):
        return self._network(x, return_rgb=False)[0]


class CodeFormer(_NetworkRestorer):
    def __init__(self, fidelity: float, device: str | None = None):
        if not 0 <= fidelity <= 1:
            raise ValueError("fidelity must be in [0, 1]")
        self.fidelity = fidelity
        self.name = f"codeformer_w{fidelity}"
        network, _ = _architectures()
        super().__init__(network(
            dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
            connect_list=["32", "64", "128", "256"]), WEIGHTS["codeformer"][0], device)

    def _forward(self, x):
        return self._network(x, w=self.fidelity, adain=True)[0]
