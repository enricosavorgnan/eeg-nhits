import torch
import torch.nn as nn
import torch.nn.functional as f
import math


class NhitsBlock(nn.Module):

    def __init__(self, idx, window_length, horizon_length, params, *args, **kwargs):
        super().__init__()
        self.horizon_length = horizon_length
        self.params = params

        pooler_name = self.params["pooler_name"]
        hidden_dim = self.params["hidden_dim"]
        downsample_freq = self.params["downsample_freqs"][idx]
        kernel_size = self.params["kernel_sizes"][idx]
        pooler_length = math.ceil(window_length / kernel_size)
        number_knots = max(horizon_length // downsample_freq, 1)

        if pooler_name == "max":
            self.pooler = nn.MaxPool1d(kernel_size=kernel_size, stride=self.params["pooler_strides"][idx], ceil_mode=True)
        elif pooler_name == "avg":
            self.pooler = nn.AvgPool1d(kernel_size=kernel_size, stride=self.params["pooler_strides"][idx], ceil_mode=True)
        else:
            self.pooler = nn.LPPool1d(kernel_size=kernel_size, stride=self.params["pooler_strides"][idx],
                                       ceil_mode=True)
        self.core = nn.Sequential(nn.Linear(pooler_length, hidden_dim),
                                  nn.GELU(),
                                  nn.Linear(hidden_dim, 2*hidden_dim),
                                  nn.GELU())
        self.backcaster = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim),
                                        nn.GELU(),
                                        nn.Linear(hidden_dim, window_length))
        self.forecaster = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim),
                                        nn.GELU(),
                                        nn.Linear(hidden_dim, number_knots))

    def forward(self, window):
        window_pooled, idx = self.pooler(window)
        window_cored = self.core(window_pooled)
        forecast = self.forecaster(window_cored)
        backcast = self.backcaster(window_cored)

        forecast_interpolate = f.interpolate(forecast, size=self.horizon_length, mode="bicubic", align_corners=True)

        return backcast, forecast_interpolate



class NhitsStack(nn.Module):

    def __init__(self, window_length, horizon_length, device, params, *args, **kwargs):
        super().__init__()
        self.device = device
        self.horizon_length = horizon_length

        self.blocks = nn.ModuleList([
            NhitsBlock(idx=i, window_length=window_length, horizon_length=self.horizon_length, params=params["block"]) for i in range(params["number_blocks"])
        ])

    def forward(self, window):
        B, C, W = window.shape
        horizon = torch.zeros(size=[B, C, self.horizon_length]).to(self.device)

        for block in self.blocks:
            backcast, forecast = block(window)
            window = window - backcast
            horizon = horizon + forecast

        return  window, horizon



class NHITS(nn.Module):

    def __init__(self, params: dict, *args, **kwargs):
        super().__init__()
        self.device = params["device"]
        self.horizon_length = params["horizon_length"]
        self.window_length = params["window_length"]

        self.stacks = nn.ModuleList([
            NhitsStack(window_length=self.window_length, horizon_length=self.horizon_length, device=self.device, params=params["stack"]) for _ in range(params["number_stacks"])
        ])

    def forward(self, window):
        B, C, W = window.shape
        horizon = torch.zeros(size=[B, C, self.horizon_length]).to(self.device)

        for stack in self.stacks:
            window, forecast =  stack(window)
            horizon = horizon + forecast

        return horizon, window




if __name__ == "__main__":
    config = {
        "device": "cpu",
        "window_length": 64,
        "horizon_length": 32,
        "number_stacks": 4,
        "stack": {
            "number_blocks": 3,
            "block": {
                "hidden_dim": 8,
                "downsample_freqs": [4, 4, 4],
                "kernel_sizes": [16, 8, 4],
                "pooler_name": "max",
                "pooler_strides": [16, 8, 4],
            }
        }
    }

    nhits = NHITS(config)
    print(nhits)

    print (sum(p.numel() for p in nhits.parameters()))