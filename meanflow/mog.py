# meanflow/mog.py
import torch
from torch.utils.data import Dataset

class MoGDataset(Dataset):
    def __init__(self, n_samples=500, dim=2, n_components=4,
                 radius=3.0, cov=0.1, seed=42, return_labels=True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        # means on a circle in the first 2 dims
        thetas = torch.linspace(0, 2*torch.pi, n_components+1)[:-1]
        means2 = radius * torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=1)  # (K,2)
        if dim > 2:
            means = torch.cat([means2, torch.zeros(n_components, dim-2)], dim=1)
        elif dim == 2:
            means = means2
        else:  # dim == 1
            means = radius * torch.cos(thetas).unsqueeze(1)

        self.means = means  # (K,D) tensor you constructed
        self.cov_scale = cov  # float
        # covariance (isotropic or full)
        if isinstance(cov, (float, int)):
            L = (cov ** 0.5) * torch.eye(dim)
        else:
            L = torch.linalg.cholesky(torch.as_tensor(cov, dtype=torch.float32))

        comp_ids = torch.randint(0, n_components, (n_samples,), generator=g)  # (N,)
        z = torch.randn(n_samples, dim, generator=g)                           # (N,D)
        x = means[comp_ids] + z @ L.T                                          # (N,D)

        self.data = x.float()                  # keep as Tensor (N,D)
        self.labels = comp_ids.long()          # Tensor (N,)
        self.return_labels = return_labels

    def __len__(self):
        # must return an int; use size(0) to be safe
        return int(self.data.size(0))

    def __getitem__(self, idx):
        x = self.data[idx]
        return x.view(1, 1, -1), self.labels[idx]
