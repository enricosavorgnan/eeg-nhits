import torch
import torch.nn as nn
import torch.nn.functional as f
import math


class RevIN(nn.Module):
    pass


class NhitsBlock(nn.Module):

    def __init__(self, idx, window_length, horizon_length, params, *args, **kwargs):
        super().__init__()
        self.horizon_length = horizon_length
        self.params = params

        # Hyper-params
        pooler_name = self.params["pooler_name"]
        hidden_dim = self.params["hidden_dim"]
        dropout = self.params["dropout"]
        downsample_freq = self.params["downsample_freqs"][idx]
        kernel_size = self.params["kernel_sizes"][idx]
        pooler_stride = self.params["pooler_strides"][idx]
        # Define the length of the pooler and the overall number of knots
        # Both depend on the frequency of the stack
        pooler_length = (window_length - kernel_size) // pooler_stride + 1
        number_knots = max(horizon_length // downsample_freq, 1)

        # Pooler
        if pooler_name == "max":
            self.pooler = nn.MaxPool1d(kernel_size=kernel_size, stride=pooler_stride, ceil_mode=True)
        elif pooler_name == "avg":
            self.pooler = nn.AvgPool1d(kernel_size=kernel_size, stride=pooler_stride, ceil_mode=True)
        else:
            self.pooler = nn.LPPool1d(kernel_size=kernel_size, stride=pooler_stride, ceil_mode=True, norm_type=2)

        # Core and Heads
        self.core = nn.Sequential(nn.Linear(pooler_length, hidden_dim),
                                  nn.GELU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, 2*hidden_dim),
                                  nn.GELU(),
                                  nn.Dropout(dropout))
        self.backcaster = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim),
                                        nn.GELU(),
                                        nn.Linear(hidden_dim, window_length))
        self.forecaster = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim),
                                        nn.GELU(),
                                        nn.Linear(hidden_dim, number_knots))


    def forward(self, window: torch.Tensor):
        window_pooled = self.pooler(window)
        window_cored = self.core(window_pooled)
        knots = self.forecaster(window_cored)
        backcast = self.backcaster(window_cored)

        # TODO: Check whether we actually enter in some of these if cases, else only keep last one
        if knots.shape[-1] == self.horizon_length:
            forecast = knots
        elif knots.shape[-1] == 1:
            forecast = knots.expand(-1, -1, self.horizon_length)
        else:
            forecast = f.interpolate(knots, size=self.horizon_length, mode="linear", align_corners=True)

        return backcast, forecast



class NhitsStack(nn.Module):

    def __init__(self, idx, window_length, horizon_length, params, *args, **kwargs):
        super().__init__()
        self.horizon_length = horizon_length

        self.blocks = nn.ModuleList([
            NhitsBlock(idx=i, window_length=window_length, horizon_length=self.horizon_length, params=params["block"])
            for i in range(params["number_blocks"])
        ])


    def forward(self, window: torch.Tensor):
        B, C, W = window.shape
        horizon = window.new_zeros((B, C, self.horizon_length))

        for block in self.blocks:
            backcast, forecast = block(window)
            window = window - backcast
            horizon = horizon + forecast

        return  window, horizon



class NHITS(nn.Module):

    def __init__(self, params: dict, *args, **kwargs):
        super().__init__()
        self.horizon_length = params["horizon_length"]
        self.window_length = params["window_length"]
        self.use_revin = params["revin_use"]

        if self.use_revin:
            self.revin = RevIN(num_channels=self.params["revin_n_channels"], eps=params["revin_eps"], affine=params["revin_affine"])
        else:
            self.revin = None

        self.stacks = nn.ModuleList([
            NhitsStack(idx=i, window_length=self.window_length, horizon_length=self.horizon_length, params=params["stack"]) for i in range(params["number_stacks"])
        ])


    def forward(self, window: torch.Tensor):
        # Normalize
        if self.revin is not None:
            residual, mu, sigma = self.revin.normalize(window)
        else:
            residual, mu, sigma = window, None, None

        # Feed
        B, C, W = residual.shape
        horizon = residual.new_zeros((B, C, self.horizon_length))
        forecasts = []

        for stack in self.stacks:
            residual, forecast = stack(residual)
            horizon = horizon + forecast
            forecasts.append(forecast)

        # Denormalize
        if self.revin is not None:
            horizon = self.revin.denormalize(window=horizon, mu=mu, sigma=sigma, add_mean=True)
            residual = self.revin.denormalize(window=residual, mu=mu, sigma=sigma, add_mean=False)
            forecasts = [self.revin.denormalize(window=forecast, mu=mu, sigma=sigma, add_mean=(i==0) )
                          for i, forecast in enumerate(forecasts)]

        return horizon, residual, forecasts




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