import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    MeanFlow MLP: u(x, t[, h], cond) -> R^{Dx}
    """
    def __init__(self, dim, time_channels=2, cond_dim=0,
                 hidden=256, layers=3, dropout=0.0, activation=nn.SiLU):
        super().__init__()
        in_features = dim + time_channels + cond_dim

        seq = [nn.Linear(in_features, hidden), activation()]
        for _ in range(layers - 1):
            seq += [nn.Linear(hidden, hidden), activation()]
            if dropout > 0:
                seq += [nn.Dropout(dropout)]
        self.backbone = nn.Sequential(*seq)
        self.head = nn.Linear(hidden, dim,bias=True)

        self.time_channels = time_channels
        self.cond_dim = cond_dim
        self.act = activation()

    def _pack_time(self, th, B: int, device, dtype):
        """
        th: tuple(t, h) or Tensor
        - t, h expected as shape (B,), (B,1), or (B,1,1,1)
        Returns: (B, 2) [t, h] on given device/dtype.
        """
        if isinstance(th, (tuple, list)):
            t, h = th
            # handle scalars by expanding to per-sample vectors
            if t.dim() == 0:
                t = t.expand(B)
            if h.dim() == 0:
                h = h.expand(B)
            # squeeze any extra dims like (B,1,1,1) -> (B,)
            t = t.to(device=device, dtype=dtype).view(B, -1)[:, :1]  # (B,1)
            h = h.to(device=device, dtype=dtype).view(B, -1)[:, :1]  # (B,1)
            return torch.cat([t, h], dim=1)                          # (B,2)
        else:
            # single time scalar/vector case -> produce (B,1)
            t = th
            if t.dim() == 0:
                t = t.expand(B)
            t = t.to(device=device, dtype=dtype).view(B, -1)[:, :1]
            return t       # (B,1)


    def forward(self, x, th, aug_cond=None):
        
        if x.dim() > 2:
            x = x.view(x.size(0), -1)   # (B, D)
        B, Dx = x.shape

        time = self._pack_time(th, B, x.device, x.dtype)  # <-- important

        parts = [x, time]
        # parts = [x]
        if aug_cond is not None:
            parts.append(aug_cond.view(B, -1))
        inp = torch.cat(parts, dim=1)                     # (B, D + time_dim + aug_dim)
        # breakpoint()
        h = self.backbone(inp)
        out = self.head(h)
        
        
        return out.view(B, 1,1,2)

