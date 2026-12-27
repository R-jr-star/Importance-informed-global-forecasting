from __future__ import annotations

import math
import os
import signal
from pathlib import Path

import numpy as np
import torch

from .common import config_id, save_json

STOP_REQUESTED = False


def request_stop(signum, frame):
    # Signal handlers only set a flag; save after a complete optimization step.
    global STOP_REQUESTED
    STOP_REQUESTED = True


def install_signal_handlers():
    for name in ("SIGTERM", "SIGUSR1", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, request_stop)


def save_checkpoint(path, payload):
    """Write to a temporary file and replace atomically to protect the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(model, windows, q, multiplier, scales, features, cfg, directory, device,
          validate=None, fixed_epochs=None):
    """Resumes batch position, optimizer and RNG, including dropout/CUDA state."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    rng = np.random.default_rng(cfg["seed"])
    epochs = cfg["max_epochs"] if fixed_epochs is None else fixed_epochs
    steps = math.ceil(cfg.get("epoch_samples", int(windows.counts.sum())) / cfg["batch_size"])
    # epoch_samples is a shared sampling budget, not a pass over all distinct windows.
    identity = config_id({"config": cfg, "cutoff_counts": windows.counts.tolist(),
                          "q": q.tolist(), "u": multiplier.tolist(), "epochs": epochs,
                          "scales": scales.tolist(), "features": features.tolist()})
    epoch, step, best_epoch, stale = 0, 0, 0, 0
    best, completed, history = float("inf"), False, []
    last = directory / "last.pt"
    if last.exists():
        # Restore the model, Adam, batch progress, and random state. Exact replay requires the same environment and device.
        state = torch.load(last, map_location=device, weights_only=False)
        if state["identity"] != identity:
            raise ValueError(f"Checkpoint/config mismatch: {directory}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        epoch, step = state["epoch"], state["step"]
        best, best_epoch, stale = state["best"], state["best_epoch"], state["stale"]
        completed, history = state["completed"], state["history"]
    def snapshot(done=False):
        save_checkpoint(last, {"identity": identity, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "epoch": epoch, "step": step, "best": best, "best_epoch": best_epoch,
            "stale": stale, "completed": done, "history": history})
    scale_tensor = torch.as_tensor(scales, device=device)
    u = torch.as_tensor(multiplier, dtype=torch.float32, device=device)
    validation_metric = cfg.get("selection_metric", "sRMSE_w")
    score_fixed_final = bool(validate is not None and fixed_epochs is not None
                             and cfg.get("selection_score_at_fixed_epoch", False))
    while epoch < epochs and not completed:
        model.train()
        while step < steps:
            lag, cov, ids, feat, y = windows.batch(rng, q, cfg["batch_size"], scales, features, device)
            optimizer.zero_grad(set_to_none=True)
            mu, sigma, _ = model(lag, cov, ids, feat)
            scale = scale_tensor[ids, None]
            # The original DeepAR shares the encoder/decoder model and includes
            # likelihood terms from both ranges. Restore original units before
            # calculating the Gaussian NLL over the complete 168+24 window.
            nll = -torch.distributions.Normal(mu*scale, sigma*scale).log_prob(y).mean(dim=1)
            penalty = sum(p.square().sum() for name, p in model.named_parameters() if "bias" not in name)
            loss = (u[ids]*nll).mean() + cfg["l2"]*penalty/2
            # Sampling uses q_i, whereas the target series weight is r_i, so u_i = r_i / q_i.
            # E_q[u_i * L_i] = sum_i r_i * L_i; do not renormalize u by its random batch sum.
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("gradient_clip", 1.))
            optimizer.step()
            step += 1
            if step % cfg.get("checkpoint_every", 100) == 0 or STOP_REQUESTED:
                snapshot()
            if STOP_REQUESTED:
                raise SystemExit(75)
        score = validate(model) if validate else None
        # Tune with validation-based early stopping; final refits use fixed_epochs, not test data.
        epoch += 1
        step = 0
        if score is not None:
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            if score_fixed_final:
                # Weight candidates share one epoch budget and must be compared
                # at exactly that budget, not at a candidate-specific earlier
                # validation minimum.  Keep the current model and final score.
                best, best_epoch, stale = score, epoch, 0
                save_checkpoint(directory / "best.pt", {
                    "model": model.state_dict(), "epoch": epoch, "score": score})
            elif score < best:
                best, best_epoch, stale = score, epoch, 0
                save_checkpoint(directory / "best.pt", {"model": model.state_dict(), "epoch": epoch, "score": score})
            else:
                stale += 1
        else:
            best_epoch = epoch
        history.append({"epoch": epoch, f"validation_{validation_metric}": score})
        completed = epoch >= epochs or (validate is not None and not score_fixed_final
                                        and stale >= cfg["patience"])
        snapshot(completed)
        save_json(directory / "history.json", history)
        print(f"{directory.name} epoch={epoch} validation={score}", flush=True)
    if validate:
        state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    return {"best_epoch": best_epoch, f"validation_{validation_metric}": best,
            "epochs_completed": epoch,
            "steps_per_epoch": steps}
