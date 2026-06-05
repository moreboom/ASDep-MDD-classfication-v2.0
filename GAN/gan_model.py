from dataclasses import dataclass

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class GANConfig:
    n_epochs: int = 1650
    lr: float = 1e-5
    beta1: float = 0.0
    beta2: float = 0.9
    latent_dim: int = 1600
    eeg_chans: int = 19
    csp_chans: int = 19
    time_pts: int = 1280
    batch_size: int = 128
    n_critic: int = 1
    lambda_gp: float = 10.0
    csp_weight: float = 0.1
    cov_weight: float = 3.0
    eigen_weight: float = 10.0
    samples_per_class: int = 0
    seed: int = 1234


class Generator(nn.Module):
    def __init__(self, latent_dim=1600, time_pts=1280):
        super().__init__()
        self.time_pts = time_pts
        self.init_layer = nn.Sequential(
            nn.Linear(latent_dim, 256 * 1 * 20),
            nn.BatchNorm1d(256 * 1 * 20),
            nn.ReLU(True),
        )
        self.upconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, kernel_size=(1, 5), stride=(1, 4), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, kernel_size=(19, 5), stride=(1, 2), padding=(0, 0)),
            nn.Tanh(),
        )

    def forward(self, z):
        out = self.init_layer(z).view(-1, 256, 1, 20)
        out = self.upconv(out)
        return out[:, :, :, : self.time_pts]


class Discriminator(nn.Module):
    def __init__(self, eeg_chans=19, csp_chans=19, time_pts=1280):
        super().__init__()
        self.eeg_chans = eeg_chans
        self.csp_chans = csp_chans
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 10, kernel_size=(1, 23), padding=(0, 11)),
            nn.LeakyReLU(0.2),
        )
        self.eeg_branch = nn.Sequential(
            nn.Conv2d(10, 30, kernel_size=(eeg_chans, 1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(30 * time_pts, 1),
        )
        self.csp_branch = nn.Sequential(
            nn.Conv2d(10, 30, kernel_size=(csp_chans, 1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(30 * time_pts, 1),
        )

    def forward(self, x):
        features = self.conv1(x)
        if x.shape[2] == self.eeg_chans:
            return self.eeg_branch(features)
        if x.shape[2] == self.csp_chans:
            return self.csp_branch(features)
        raise ValueError(f"Unexpected channel size: {x.shape[2]}")


def weights_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(module.weight, a=0.2)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def compute_gradient_penalty(discriminator, real_samples, fake_samples):
    device = real_samples.device
    alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    validity = discriminator(interpolates)
    grad_outputs = torch.ones(real_samples.size(0), 1, device=device)
    gradients = autograd.grad(
        outputs=validity,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def project_csp(fake_imgs, w_projection):
    projection = w_projection.to(fake_imgs.device)
    projected = torch.empty_like(fake_imgs)
    for idx in range(fake_imgs.shape[0]):
        projected[idx, 0] = projection @ fake_imgs[idx, 0]
    return projected


def covariance_constraint(fake_imgs, cov, dis_mean, dis_std, p_matrix, b_matrix):
    fake_np = fake_imgs.detach().cpu().numpy()
    btp = b_matrix.T @ p_matrix
    cov_losses = []
    eigen_losses = []

    for sample in fake_np[:, 0]:
        sample_cov = sample @ sample.T
        trace = np.trace(sample_cov)
        if trace == 0:
            continue
        sample_cov = sample_cov / trace
        cov_distance = np.sqrt(np.sum(np.power(sample_cov - cov, 2)))
        cov_loss_vec = np.abs(cov_distance - dis_mean) / (dis_std + 1e-8)
        if np.all(cov_loss_vec <= 1):
            cov_loss_vec = np.zeros_like(cov_loss_vec)
        cov_losses.append(np.mean(cov_loss_vec))

        eigen_map = btp @ sample_cov @ btp.T
        eigen_value = np.mean(np.diag(eigen_map)[:4])
        eigen_losses.append(np.abs(np.log(np.maximum(eigen_value, 1e-8))))

    cov_loss = np.clip(np.mean(cov_losses) if cov_losses else 0.0, 0, 10).astype(np.float32)
    eigen_loss = np.clip(np.mean(eigen_losses) if eigen_losses else 0.0, 0, 10).astype(np.float32)
    return cov_loss, eigen_loss


def train_class_wgan(data, csp_data, cov, dis_mean, dis_std, p_matrix, b_matrix, w_projection, config, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    real = torch.tensor(data[:, None, :, :], dtype=torch.float32)
    real_csp = torch.tensor(csp_data[:, None, :, :], dtype=torch.float32)
    loader = DataLoader(TensorDataset(real, real_csp), batch_size=config.batch_size, shuffle=True, drop_last=False)

    generator = Generator(config.latent_dim, config.time_pts).to(device)
    discriminator = Discriminator(config.eeg_chans, config.csp_chans, config.time_pts).to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=config.lr * 0.95, betas=(config.beta1, config.beta2))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=config.lr * 5, betas=(config.beta1, config.beta2))

    cov = np.asarray(cov, dtype=np.float32)
    dis_mean = np.asarray(dis_mean, dtype=np.float32)
    dis_std = np.asarray(dis_std, dtype=np.float32)
    p_matrix = np.asarray(p_matrix, dtype=np.float32)
    b_matrix = np.asarray(b_matrix, dtype=np.float32)
    w_projection = torch.tensor(np.asarray(w_projection, dtype=np.float32).T, dtype=torch.float32, device=device)

    for epoch in range(1, config.n_epochs + 1):
        for batch_idx, (real_batch, csp_batch) in enumerate(loader):
            real_batch = real_batch.to(device)
            csp_batch = csp_batch.to(device)
            z = torch.randn(real_batch.shape[0], config.latent_dim, device=device)
            fake_batch = generator(z)
            fake_csp_batch = project_csp(fake_batch, w_projection)

            optimizer_d.zero_grad()
            real_validity = discriminator(real_batch)
            fake_validity = discriminator(fake_batch.detach())
            real_csp_validity = discriminator(csp_batch)
            fake_csp_validity = discriminator(fake_csp_batch.detach())
            gp = compute_gradient_penalty(discriminator, real_batch, fake_batch.detach())
            csp_gp = compute_gradient_penalty(discriminator, csp_batch, fake_csp_batch.detach())
            d_loss = (
                -real_validity.mean()
                + fake_validity.mean()
                + config.lambda_gp * gp
                + config.csp_weight * (-real_csp_validity.mean() + fake_csp_validity.mean() + config.lambda_gp * csp_gp)
            )
            d_loss.backward()
            optimizer_d.step()

            if batch_idx % config.n_critic == 0:
                optimizer_g.zero_grad()
                z = torch.randn(real_batch.shape[0], config.latent_dim, device=device)
                fake_batch = generator(z)
                fake_csp_batch = project_csp(fake_batch, w_projection)
                cov_loss, eigen_loss = covariance_constraint(
                    fake_batch, cov, dis_mean, dis_std, p_matrix, b_matrix
                )
                g_loss = -discriminator(fake_batch).mean() - config.csp_weight * discriminator(fake_csp_batch).mean()
                g_loss = g_loss + config.cov_weight * torch.tensor(cov_loss, device=device)
                g_loss = g_loss + config.eigen_weight * torch.tensor(eigen_loss, device=device)
                g_loss.backward()
                optimizer_g.step()

        if epoch == 1 or epoch % 50 == 0 or epoch == config.n_epochs:
            print(f"epoch={epoch}/{config.n_epochs} d_loss={float(d_loss):.6f} g_loss={float(g_loss):.6f}")

    sample_count = config.samples_per_class or data.shape[0]
    generated = []
    generator.eval()
    with torch.no_grad():
        while sum(part.shape[0] for part in generated) < sample_count:
            batch = min(config.batch_size, sample_count - sum(part.shape[0] for part in generated))
            z = torch.randn(batch, config.latent_dim, device=device)
            generated.append(generator(z).cpu().numpy()[:, 0])
    return np.concatenate(generated, axis=0)[:sample_count].astype(np.float32)
