# coding: utf-8
"""Loading the released DetIE checkpoints (saved with pytorch-lightning 1.1.8 / torch 1.7)
with a current torch + Lightning stack, on any device.

`LightningModule.load_from_checkpoint` of Lightning 2.x cannot restore these checkpoints
reliably (hparams handling and torch.load defaults changed), so the model is built from
`hparams.yaml` and the `state_dict` is loaded directly.
"""
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from omegaconf import DictConfig, OmegaConf

from . import models
from .device import get_device

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEDULER_CFG = {"name": "ExponentialLR", "gamma": 1}

# buffers that older transformers versions kept in the state dict and newer ones compute on the fly
IGNORABLE_UNEXPECTED_SUFFIXES = ("embeddings.position_ids", "embeddings.token_type_ids")

# Options that did not exist when a checkpoint was trained must not take today's config default.
# The released version_243 / version_263 checkpoints predate `join_is`: with join_is=False their
# CaRB predictions reproduce the shipped systems_output files exactly, with join_is=True they do not.
MISSING_KEY_OVERRIDES = {"join_is": False}


def default_model_cfg() -> DictConfig:
    """`model` section of the repository config (config.yaml + model/detie-cut.yaml) without Hydra.

    Used to fill options missing from a checkpoint's hparams.yaml (e.g. `join_is`, `join_tokens`,
    which were added to the config after the released checkpoints were trained).
    """
    config_dir = REPO_ROOT / "config"
    merged = OmegaConf.merge(OmegaConf.load(str(config_dir / "model" / "detie-cut.yaml")),
                             OmegaConf.load(str(config_dir / "config.yaml")))
    return OmegaConf.create(OmegaConf.to_container(merged.model, resolve=True))


def read_hparams(hparams_path) -> DictConfig:
    hparams = OmegaConf.load(str(hparams_path))
    if "model_cfg" not in hparams:
        raise ValueError(f"{hparams_path} has no 'model_cfg' section; keys: {list(hparams.keys())}")
    return hparams


def load_detie(
    ckpt_path,
    hparams_path,
    model_name: Optional[str] = None,
    device: Optional[torch.device] = None,
    scheduler_cfg=None,
    encoder_from_config: bool = True,
    cache_dir: Optional[str] = None,
    defaults: Optional[DictConfig] = None,
):
    """Build the model from hparams.yaml and load weights from best.ckpt.

    :param encoder_from_config: build the BERT encoder from its config instead of downloading
        the pretrained weights (they are overwritten by the checkpoint anyway)
    :param cache_dir: HF cache dir for tokenizer/config files; defaults to <repo>/results/cache
    :param defaults: model config used for keys absent from hparams.yaml (default: the repository config)
    """
    device = device or get_device()
    hparams = read_hparams(hparams_path)

    defaults = defaults if defaults is not None else default_model_cfg()
    # the checkpoint's own hyper-parameters win; the current config only fills in options that did not exist yet
    saved_model_cfg = OmegaConf.to_container(hparams.model_cfg, resolve=True)
    model_cfg = OmegaConf.merge(defaults, saved_model_cfg)
    model_cfg = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
    OmegaConf.set_struct(model_cfg, False)
    for key, value in MISSING_KEY_OVERRIDES.items():
        if key not in saved_model_cfg:
            logging.info("hparams.yaml has no '%s'; using %r (checkpoint predates this option)", key, value)
            model_cfg[key] = value
    model_cfg.encoder_from_config = encoder_from_config
    model_cfg.cache_dir = cache_dir or os.environ.get("DETIE_CACHE_DIR") or str(REPO_ROOT / "results" / "cache")

    opt_cfg = hparams.get("opt_cfg", OmegaConf.create({"name": "Adam", "lr": 1e-4, "weight_decay": 1e-6}))
    if scheduler_cfg is None:
        scheduler_cfg = hparams.get("scheduler_cfg", OmegaConf.create(DEFAULT_SCHEDULER_CFG))
    scheduler_cfg = OmegaConf.create(OmegaConf.to_container(scheduler_cfg, resolve=True))

    model_class = getattr(models, model_name or model_cfg.name)
    model = model_class(model_cfg, opt_cfg, scheduler_cfg)

    # the checkpoint pickles omegaconf objects, hence weights_only=False (trusted file from the authors)
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    unexpected = [k for k in unexpected if not k.endswith(IGNORABLE_UNEXPECTED_SUFFIXES)]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing}, unexpected={unexpected}")

    logging.info(
        "DetIE %s loaded from %s (lightning %s, epoch %s) onto %s",
        model_class.__name__, ckpt_path, checkpoint.get("pytorch-lightning_version"), checkpoint.get("epoch"), device,
    )
    return model.to(device).eval()


def load_detie_version(version: int, log_dir=None, **kwargs):
    """Load results/logs/default/version_<N>/{checkpoints/best.ckpt,hparams.yaml}."""
    log_dir = Path(log_dir) if log_dir else REPO_ROOT / "results" / "logs" / "default"
    version_dir = log_dir / f"version_{version}"
    return load_detie(version_dir / "checkpoints" / "best.ckpt", version_dir / "hparams.yaml", **kwargs)
