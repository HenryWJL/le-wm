import os
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor, SaveCkptCallback


def sample_orthonormal_probes(
    batch_size: int,
    latent_dim: int,
    num_probes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return K orthonormal probe vectors per batch item: shape (B, K, D)."""
    assert num_probes <= latent_dim
    # QR in float32 for numerical stability under AMP (fp16/bf16).
    g = torch.randn(batch_size, latent_dim, num_probes, device=device, dtype=torch.float32)
    q, _ = torch.linalg.qr(g, mode="reduced")
    return q.transpose(1, 2).to(dtype)


# def rollout_predictor(
#     predictor,
#     z0: torch.Tensor,
#     actions: torch.Tensor,
#     action_encoder,
#     history_size: int,
#     readout=None,
# ):
#     """Roll out using the rolling latent/action history used by ``JEPA.rollout``."""
#     outputs = []
#     z_history = z0
#     T = actions.shape[1]
#     H = history_size
#     action_history = actions[:, :H]
#     future_actions = actions[:, H:]
#     for t in range(T - H):
#         z_window = z_history[:, -history_size:]
#         action_window = action_encoder(action_history[:, -history_size:])
#         z = predictor(z_window, action_window)[:, -1]
#         outputs.append(readout(z) if readout is not None else z)
#         z_history = torch.cat((z_history, z.unsqueeze(1)), dim=1)
#         if t < T - H - 1:
#             action_history = torch.cat(
#                 (action_history, future_actions[:, t : t + 1]), dim=1
#             )
#     return torch.stack(outputs, dim=-2)


# def observability_regularizer(
#     predictor,
#     z0: torch.Tensor,
#     actions: torch.Tensor,
#     action_encoder,
#     history_size: int,
#     readout=None,
#     num_probes: int = 16,
#     eps: float = 1e-2,
#     delta: float = 1e-3,
#     target_scale: float = 1.0,
# ) -> torch.Tensor:
#     """Estimate the horizon-averaged observability Gramian with random probes."""
#     batch_size, _, latent_dim = z0.shape
#     horizon = actions.shape[1] - history_size
#     num_probes = min(num_probes, latent_dim)

#     base_rollout = rollout_predictor(
#         predictor,
#         z0,
#         actions,
#         action_encoder,
#         history_size,
#         readout,
#     )
#     probes = sample_orthonormal_probes(
#         batch_size, latent_dim, num_probes, z0.device, z0.dtype
#     )

#     perturbed_z0 = z0.unsqueeze(1).expand(
#         batch_size, num_probes, *z0.shape[1:]
#     ).clone()
#     perturbed_z0[:, :, -1] += eps * probes
#     perturbed_z0 = perturbed_z0.reshape(
#         batch_size * num_probes, *z0.shape[1:]
#     )
#     repeated_actions = actions.unsqueeze(1).expand(
#         batch_size, num_probes, *actions.shape[1:]
#     ).reshape(batch_size * num_probes, *actions.shape[1:])
#     perturbed_rollout = rollout_predictor(
#         predictor,
#         perturbed_z0,
#         repeated_actions,
#         action_encoder,
#         history_size,
#         readout,
#     )
#     output_dim = perturbed_rollout.shape[-1]
#     perturbed_rollout = perturbed_rollout.reshape(
#         batch_size, num_probes, horizon, output_dim
#     )

#     sensitivity = (
#         (perturbed_rollout - base_rollout.unsqueeze(1)) / eps
#     ).reshape(batch_size, num_probes, horizon * output_dim)
#     sensitivity = sensitivity.float()
#     gramian = torch.bmm(sensitivity, sensitivity.transpose(1, 2)) / (
#         horizon * target_scale
#     )

#     identity = torch.eye(num_probes, device=z0.device, dtype=torch.float32).unsqueeze(0)
#     trace = torch.diagonal(gramian, dim1=-2, dim2=-1).sum(dim=-1)
#     _, logdet = torch.linalg.slogdet(gramian + delta * identity)
#     return ((trace - logdet) / num_probes - (1.0 - delta)).mean()


def rollout_predictor(
    predict_fn,               # pass self.model.predict
    z0: torch.Tensor,         # (B, H, D)
    act_emb: torch.Tensor,    # (B, T, D_a) pre-encoded, detached actions
    history_size: int,
    readout=None,
):
    outputs = []
    z_history = z0
    T = act_emb.shape[1]
    H = history_size
    assert T > H, f"Need at least history_size + 1 action steps, got T={T}, H={H}"
    for t in range(T - H):
        z_window = z_history[:, -H:]
        action_window = act_emb[:, t : t + H]
        z = predict_fn(z_window, action_window)[:, -1]
        outputs.append(readout(z) if readout is not None else z)
        z_history = torch.cat((z_history, z.unsqueeze(1)), dim=1)
    return torch.stack(outputs, dim=-2)


def observability_regularizer(
    predict_fn,
    z0: torch.Tensor,         # (B, H, D)
    actions: torch.Tensor,    # (B, T, A)
    action_encoder,
    history_size: int,
    readout=None,
    num_probes: int = 16,
    eps: float = 1e-2,
    delta: float = 1e-3,
    target_scale: float = 1.0,
) -> torch.Tensor:
    B = z0.shape[0]
    z0 = z0.detach()
    actions = actions.detach()
    latent_dim = z0.shape[-1]
    horizon = actions.shape[1] - history_size
    assert horizon >= 1, f"Invalid horizon={horizon}; check action sequence length."
    num_probes = min(num_probes, latent_dim)

    # Disable AMP autocast and run finite differences strictly in float32
    with torch.amp.autocast(device_type=z0.device.type, enabled=False):
        z0_f32 = z0.float()
        # Encode actions once in fp32 (detached), then expand across probes
        with torch.no_grad():
            act_emb = action_encoder(actions.float())

        base_rollout = rollout_predictor(
            predict_fn, z0_f32, act_emb, history_size, readout
        )
        probes = sample_orthonormal_probes(
            B, latent_dim, num_probes, z0.device, torch.float32
        )

        # Coherent shift across history window (avoids artificial velocity spike)
        perturbed_z0 = (
            z0_f32.unsqueeze(1) + eps * probes.unsqueeze(2)
        ).reshape(B * num_probes, *z0_f32.shape[1:])
        repeated_act = (
            act_emb.unsqueeze(1)
            .expand(B, num_probes, *act_emb.shape[1:])
            .reshape(B * num_probes, *act_emb.shape[1:])
        )
        perturbed_rollout = rollout_predictor(
            predict_fn, perturbed_z0, repeated_act, history_size, readout
        )

        output_dim = perturbed_rollout.shape[-1]
        perturbed_rollout = perturbed_rollout.reshape(B, num_probes, horizon, output_dim)

        sensitivity = (
            (perturbed_rollout - base_rollout.unsqueeze(1)) / eps
        ).reshape(B, num_probes, horizon * output_dim)
        gramian = torch.bmm(sensitivity, sensitivity.transpose(1, 2)) / (
            horizon * target_scale
        )
        # gramian = 0.5 * (gramian + gramian.transpose(-1, -2))

        identity = torch.eye(num_probes, device=z0.device, dtype=torch.float32).unsqueeze(0)
        trace = torch.diagonal(gramian, dim1=-2, dim2=-1).sum(dim=-1)
        _, logdet = torch.linalg.slogdet(gramian + delta * identity)
        return ((trace - logdet) / num_probes - (1.0 - delta)).mean()


@contextmanager
def _deterministic_modules(*modules):
    """Disable dropout and batch-stat updates during finite-difference probes."""
    training_states = {
        child: child.training
        for module in modules
        for child in module.modules()
    }
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for module, training in training_states.items():
            module.training = training


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight
    observability_weight = cfg.loss.observability.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    # Only keep the first (history_size + num_preds) elements for computing LeWM objectives, and use
    # the full actions (history_size + horizon) for computing observability loss
    full_actions = batch["action"]
    print("Full Action Shape: ", full_actions.shape)
    batch = {
        key: value[:, :ctx_len + n_preds] if isinstance(value, torch.Tensor) and value.ndim >= 2 else value
        for key, value in batch.items()
    }
    output = self.model.encode(batch)

    emb = output["emb"]  # (B, history_size + horizon, D)
    act_emb = output["act_emb"]
    print("Action Embedding Shape: ", act_emb)

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    # Observability loss
    with _deterministic_modules(
        self.model.predictor, self.model.action_encoder
    ):
        output["observability_loss"] = observability_regularizer(
            predict_fn=self.model.predict,
            z0=ctx_emb,
            actions=full_actions,
            action_encoder=self.model.action_encoder,
            history_size=ctx_len,
            readout=None,
            **cfg.loss.observability.kwargs,
        )
    output["loss"] = (
        output["pred_loss"]
        + lambd * output["sigreg_loss"]
        + observability_weight * output["observability_loss"]
    )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return


if __name__ == "__main__":
    run()
