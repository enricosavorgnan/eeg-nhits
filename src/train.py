"""Train a NHITS instance"""

import copy
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import NHITS



def train(model: NHITS,
          train_loader: DataLoader,
          calibration_loader: DataLoader,
          lr: float|int = 1e-3,
          lr_weight_decay: float|int = 1e-4,
          loss_criterion: str = "mse",           # "mse" | "huber"
          loss_weight: float|int = 0.5,
          number_epochs: int = 50,
          patience_epochs: int = 10,
          grad_clip_max: float|int|None = None,
          device: torch.device|str = "cpu",
          log_every: int = 5,
          checkpoint_path: str|None = None):

    model.to(device)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=lr_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=number_epochs)
    criterion = nn.MSELoss() if loss_criterion == "mse" else nn.HuberLoss(delta=1.0)

    train_losses = {"train_total": [], "train_forecast": [], "train_backcast": []}
    val_losses = {"val_total": [], "val_forecast": [], "val_backcast": []}

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    count_no_improve = 0

    for epoch in tqdm(range(number_epochs)):
        epoch_loss_total = 0
        epoch_loss_forecast = 0
        epoch_loss_backcast = 0
        epoch_val_loss_total = 0
        epoch_val_loss_forecast = 0
        epoch_val_loss_backcast = 0

        # Train
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            size = x.size(0)

            forecast, backcast_residual, _ = model(x)
            loss_forecast = criterion(forecast, y)
            loss_backcast = criterion(backcast_residual, torch.zeros_like(backcast_residual))
            loss = loss_forecast + loss_weight * loss_backcast

            optimizer.zero_grad()
            loss.backward()
            if grad_clip_max is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max)
            optimizer.step()

            epoch_loss_total += loss.detach().item() * size
            epoch_loss_forecast += loss_forecast.detach().item() * size
            epoch_loss_backcast += loss_backcast.detach().item() * size

        scheduler.step()
        train_losses["train_total"].append(epoch_loss_total / len(train_loader.dataset) )
        train_losses["train_forecast"].append(epoch_loss_forecast / len(train_loader.dataset) )
        train_losses["train_backcast"].append(epoch_loss_backcast / len(train_loader.dataset) )

        # Validate
        model.eval()
        with torch.no_grad():
            for batch in calibration_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                size = x.size(0)

                forecast, backcast_residual, _ = model(x)
                val_loss_forecast = criterion(forecast, y)
                val_loss_backcast = criterion(backcast_residual, torch.zeros_like(backcast_residual))
                val_loss = val_loss_forecast + loss_weight * val_loss_backcast

                epoch_val_loss_total += val_loss.detach().item() * size
                epoch_val_loss_forecast += val_loss_forecast.detach().item() * size
                epoch_val_loss_backcast += val_loss_backcast.detach().item() * size
        val_losses["val_total"].append(epoch_val_loss_total / len(calibration_loader.dataset))
        val_losses["val_forecast"].append(epoch_val_loss_forecast / len(calibration_loader.dataset))
        val_losses["val_backcast"].append(epoch_val_loss_backcast / len(calibration_loader.dataset))

        # Early Stopping
        if val_losses["val_total"][-1] < best_val_loss:
            best_val_loss = val_losses["val_total"][-1]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            count_no_improve = 0
            if checkpoint_path is not None:
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save({
                        "epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "model_state_dict": best_state,
                        "history": train_losses | val_losses,
                    }, checkpoint_path)
        else:
            count_no_improve += 1
        if count_no_improve >= patience_epochs:
            print(f"Early stopping at epoch {epoch+1}/{number_epochs}.\tBest epoch: {best_epoch+1}.")
            break

        # Print
        if (epoch + 1) % log_every == 0 or epoch == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1:>3}/{number_epochs} | lr={cur_lr:.2e} | "
                  f"Train: {train_losses['train_total'][-1]:.4f} (F={train_losses['train_forecast'][-1]:.4f}, B={train_losses['train_backcast'][-1]:.4f}) | "
                  f"Val: {val_losses['val_total'][-1]:.4f} (F={val_losses['val_forecast'][-1]:.4f}, B={val_losses['val_backcast'][-1]:.4f})")

    if best_state is not None:
        model.load_state_dict(best_state)

    history = train_losses | val_losses
    return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_val_loss}
