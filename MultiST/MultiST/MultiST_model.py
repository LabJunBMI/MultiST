import contextlib

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from tqdm import tqdm

from .MultiST_module import (MultiST_module, MultiST_impute_module, MMD_Generator,
                             MMD_Discriminator, fisher_mmd)


@contextlib.contextmanager
def frozen_batchnorm(model):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    states = [m.training for m in bns]
    for m in bns:
        m.eval()
    try:
        yield
    finally:
        for m, s in zip(bns, states):
            m.train(s)


def _as_sparse_tensor(a):
    if isinstance(a, torch.Tensor):
        t = a if a.is_sparse else a.to_sparse()
    elif hasattr(a, "tocoo"):
        a = a.tocoo()
        t = torch.sparse_coo_tensor(np.vstack([a.row, a.col]).astype(np.int64), a.data, a.shape)
    else:
        t = torch.as_tensor(np.asarray(a)).to_sparse()
    return t.coalesce().float()


def full_adjacency_bce(z, adj_label_sparse, chunk_size=1024, pos_weight=1.0):
    from torch.utils.checkpoint import checkpoint
    n = z.shape[0]
    idx = adj_label_sparse.indices()
    vals = adj_label_sparse.values().to(z.dtype)
    s_pos = (z[idx[0]] * z[idx[1]]).sum(1)
    pos_term = (vals * (pos_weight * F.softplus(-s_pos) - F.softplus(s_pos))).sum()

    def block(zc, zf):
        return F.softplus(zc @ zf.t()).sum()

    sp_sum = z.new_zeros(())
    for s in range(0, n, chunk_size):
        sp_sum = sp_sum + checkpoint(block, z[s:s + chunk_size], z, use_reentrant=False)
    return (sp_sum + pos_term) / (n * n)


class MultiST:
    def __init__(
            self,
            X,
            graph_dict,
            rec_w=10,
            gcn_w=0.1,
            self_w=1,
            dec_kl_w=1,
            use_gan=False,
            gan_w=0.5,
            mmd_w=0.3,
            fisher_batch_size=32,
            mode='clustering',
            device='cuda:0',
            dec_cluster_n=10,
            mask_rate=0.8,
            cons_w=None,
            gan_warmup=10,
            gan_update_interval=5,
            dense_graph_max=10000,
            graph_chunk_size=1024,
            gcn_out_act='relu',
            graph_loss='full',
            graph_pos_weight=False,
            use_mask=True,
            gan_mode='standard',
            latent_align='fisher',
            align_detach_real=True,
            fisher_normalize=True,
    ):
        if graph_loss not in ('full', 'mask'):
            raise ValueError("graph_loss must be 'full' or 'mask'")
        if gan_mode not in ('standard', 'wgan'):
            raise ValueError("gan_mode must be 'standard' or 'wgan'")
        if latent_align not in ('fisher', 'mean'):
            raise ValueError("latent_align must be 'fisher' or 'mean'")
        self.rec_w = rec_w
        self.gcn_w = gcn_w
        self.self_w = self_w
        self.dec_kl_w = dec_kl_w
        self.use_gan = use_gan
        self.gan_w = gan_w
        self.cons_w = gan_w if cons_w is None else cons_w
        self.mmd_w = mmd_w
        self.fisher_batch_size = fisher_batch_size
        self.gan_warmup = gan_warmup
        self.gan_update_interval = gan_update_interval
        self.graph_loss = graph_loss
        self.use_mask = use_mask
        self.gan_mode = gan_mode
        self.latent_align = latent_align
        self.align_detach_real = align_detach_real
        self.fisher_normalize = fisher_normalize
        self.clipping_param = 0.01
        self.device = device
        self.mode = mode
        self.history = []

        self.cell_num = len(X)
        self.X = torch.FloatTensor(X.copy()).to(self.device)
        self.input_dim = self.X.shape[1]
        self.adj_norm = graph_dict["adj_norm"].to(self.device)
        self.norm_value = graph_dict["norm_value"]
        self.graph_chunk_size = graph_chunk_size

        self.adj_label_sparse = _as_sparse_tensor(graph_dict["adj_label"]).to(self.device)
        if tuple(self.adj_label_sparse.shape) != (self.cell_num, self.cell_num):
            raise ValueError(f"adj_label must be N x N, got {tuple(self.adj_label_sparse.shape)}")
        n_pos = float(self.adj_label_sparse.values().sum())
        self.pos_weight = (self.cell_num ** 2 - n_pos) / n_pos if graph_pos_weight else 1.0
        self.adj_label = None
        if graph_loss == 'full' and self.cell_num <= dense_graph_max:
            self.adj_label = self.adj_label_sparse.to_dense()
        if graph_loss == 'mask':
            if 'mask' not in graph_dict:
                raise ValueError("graph_loss='mask' needs graph_dict['mask']")
            self.adj_mask = graph_dict['mask'].to(self.device).coalesce()

        kw = dict(dec_cluster_n=dec_cluster_n, mask_rate=mask_rate, gcn_out_act=gcn_out_act)
        if self.mode == 'clustering':
            self.model = MultiST_module(self.input_dim, **kw).to(self.device)
        elif self.mode == 'imputation':
            self.model = MultiST_impute_module(self.input_dim, **kw).to(self.device)
        else:
            raise ValueError(f'{self.mode} is not currently supported!')
        self.latent_dim = self.model.latent_dim

        if self.use_gan:
            self._init_gan_components()

    def _init_gan_components(self):
        self.generator = MMD_Generator(self.latent_dim, self.input_dim).to(self.device)
        self.discriminator = MMD_Discriminator(self.input_dim).to(self.device)
        self.optimizer_g = torch.optim.RMSprop(self.generator.parameters(), lr=0.0001)
        self.optimizer_d = torch.optim.RMSprop(self.discriminator.parameters(), lr=0.0001)

    def generate_noise_data(self, n=None):
        return torch.randn((n or self.cell_num, self.latent_dim), device=self.device)

    def update_gan_components(self, real_data, epoch):
        if not self.use_gan or epoch % self.gan_update_interval != 0:
            return 0.0, 0.0
        real_data = real_data.detach()

        self.optimizer_d.zero_grad()
        with torch.no_grad():
            fake = self.generator(self.generate_noise_data())
        real_logit = self.discriminator(real_data)
        fake_logit = self.discriminator(fake)
        if self.gan_mode == 'standard':
            d_loss = (F.binary_cross_entropy_with_logits(real_logit, torch.ones_like(real_logit))
                      + F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit)))
        else:
            d_loss = -torch.mean(real_logit) + torch.mean(fake_logit)
        d_loss.backward()
        self.optimizer_d.step()
        if self.gan_mode == 'wgan':
            for p in self.discriminator.parameters():
                p.data.clamp_(-self.clipping_param, self.clipping_param)

        self.optimizer_g.zero_grad()
        fake_logit = self.discriminator(self.generator(self.generate_noise_data()))
        if self.gan_mode == 'standard':
            g_loss = F.binary_cross_entropy_with_logits(fake_logit, torch.ones_like(fake_logit))
        else:
            g_loss = -torch.mean(fake_logit)
        g_loss.backward()
        self.optimizer_g.step()
        return d_loss.item(), g_loss.item()

    def _encode_synthetic(self):
        with torch.no_grad():
            fake = self.generator(self.generate_noise_data())
        with frozen_batchnorm(self.model):
            fake_z, _, _, _, fake_q, _, _, _ = self.model(fake, self.adj_norm, mask=False)
        return fake_z, fake_q

    def _latent_align(self, latent_z, fake_z):
        if self.latent_align == 'fisher':
            real = latent_z.detach() if self.align_detach_real else latent_z
            return fisher_mmd(real, fake_z, self.generator, normalize=self.fisher_normalize)
        return torch.mean((latent_z.detach().mean(0) - fake_z.mean(0)) ** 2)

    def _graph_loss(self, latent_z, mu, logvar):
        KLD = -0.5 / self.cell_num * torch.mean(torch.sum(
            1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1))
        if self.graph_loss == 'mask':
            preds = self.model.dc(latent_z, self.adj_mask)
            cost = self.norm_value * F.binary_cross_entropy_with_logits(preds, self.adj_mask.values())
        elif self.adj_label is not None:
            pw = torch.tensor(self.pos_weight, device=self.device)
            cost = self.norm_value * F.binary_cross_entropy_with_logits(
                self.model.dc(latent_z), self.adj_label, pos_weight=pw)
        else:
            cost = self.norm_value * full_adjacency_bce(
                latent_z, self.adj_label_sparse, self.graph_chunk_size, self.pos_weight)
        return cost + KLD

    def train_without_dec(self, epochs=200, lr=0.01, decay=0.01, N=1):
        self.optimizer = torch.optim.Adam(params=list(self.model.parameters()), lr=lr, weight_decay=decay)
        print(f"Stage I (GAN: {self.use_gan})...")

        for epoch in tqdm(range(epochs)):
            self.model.train()
            self.optimizer.zero_grad()

            latent_z, mu, logvar, de_feat, q, feat_x, gnn_z, loss_mask = self.model(
                self.X, self.adj_norm, mask=self.use_mask)
            loss_graph = self._graph_loss(latent_z, mu, logvar)
            loss_rec = reconstruction_loss(de_feat, self.X)
            if not self.use_mask:
                loss_mask = torch.zeros((), device=self.device)

            loss_gan = torch.zeros((), device=self.device)
            if self.use_gan and epoch >= self.gan_warmup:
                fake_z, _ = self._encode_synthetic()
                loss_gan = self._latent_align(latent_z, fake_z)

            total_loss = (self.rec_w * loss_rec +
                          self.gcn_w * loss_graph +
                          self.self_w * loss_mask +
                          self.gan_w * loss_gan)
            total_loss.backward()
            self.optimizer.step()

            d_loss, g_loss = self.update_gan_components(self.X, epoch)
            self.history.append(dict(stage='I', epoch=epoch, total=total_loss.item(), rec=loss_rec.item(),
                                     graph=loss_graph.item(), mask=loss_mask.item(), gan=loss_gan.item(),
                                     d=d_loss, g=g_loss))

            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Total={total_loss.item():.4f}, Rec={loss_rec.item():.4f}, "
                      f"Graph={loss_graph.item():.4f}, Mask={loss_mask.item():.4f}, GAN={loss_gan.item():.4f}")
                if self.use_gan:
                    print(f"  D_loss={d_loss:.4f}, G_loss={g_loss:.4f}")

    def train_with_dec(self, epochs=200, preepoch=200, dec_interval=20, dec_tol=0.00, N=1):
        self.train_without_dec(epochs=preepoch)

        test_z, _, _, _ = self.process()
        K = self.model.dec_cluster_n
        kmeans = KMeans(n_clusters=K, n_init=K * 2, random_state=42)
        y_pred_last = np.copy(kmeans.fit_predict(test_z))
        self.model.cluster_layer.data = torch.tensor(
            kmeans.cluster_centers_, dtype=self.model.cluster_layer.dtype, device=self.device)

        print(f"Stage II DEC (GAN: {self.use_gan})...")
        for epoch_id in tqdm(range(epochs)):
            if epoch_id % dec_interval == 0:
                _, tmp_q, _, _ = self.process()
                tmp_p = target_distribution(torch.tensor(tmp_q)).to(self.device)
                y_pred = tmp_p.cpu().numpy().argmax(1)
                delta_label = np.sum(y_pred != y_pred_last).astype(np.float32) / y_pred.shape[0]
                y_pred_last = np.copy(y_pred)
                if epoch_id > 0 and delta_label < dec_tol:
                    print(f'delta_label {delta_label:.4f} < tol {dec_tol}')
                    print('Reached tolerance threshold. Stopping training.')
                    break

            self.model.train()
            self.optimizer.zero_grad()
            latent_z, mu, logvar, de_feat, out_q, feat_x, gnn_z, _ = self.model(
                self.X, self.adj_norm, mask=False)

            loss_graph = self._graph_loss(latent_z, mu, logvar)
            loss_rec = reconstruction_loss(de_feat, self.X)
            loss_kl = F.kl_div(out_q.log(), tmp_p)

            loss_cons = torch.zeros((), device=self.device)
            if self.use_gan:
                fake_z, fake_q = self._encode_synthetic()
                loss_cons = F.kl_div(fake_q.log(), out_q.detach()) + self._latent_align(latent_z, fake_z)

            total_loss = (self.rec_w * loss_rec +
                          self.gcn_w * loss_graph +
                          self.dec_kl_w * loss_kl +
                          self.cons_w * loss_cons)
            total_loss.backward()
            self.optimizer.step()

            d_loss, g_loss = self.update_gan_components(self.X, epoch_id)
            self.history.append(dict(stage='II', epoch=epoch_id, total=total_loss.item(), rec=loss_rec.item(),
                                     graph=loss_graph.item(), kl=loss_kl.item(), cons=loss_cons.item(),
                                     d=d_loss, g=g_loss))

            if epoch_id % 20 == 0:
                print(f"DEC Epoch {epoch_id}: Total={total_loss.item():.4f}, KL={loss_kl.item():.4f}, "
                      f"Rec={loss_rec.item():.4f}, Cons={loss_cons.item():.4f}")

    def save_model(self, save_model_file):
        save_dict = {'state_dict': self.model.state_dict()}
        if self.use_gan:
            save_dict['generator_state_dict'] = self.generator.state_dict()
            save_dict['discriminator_state_dict'] = self.discriminator.state_dict()
        torch.save(save_dict, save_model_file)
        print('Saving model to %s' % save_model_file)

    def load_model(self, save_model_file):
        saved_state_dict = torch.load(save_model_file, map_location=self.device)
        self.model.load_state_dict(saved_state_dict['state_dict'])
        if self.use_gan and 'generator_state_dict' in saved_state_dict:
            if not hasattr(self, 'generator'):
                self._init_gan_components()
            self.generator.load_state_dict(saved_state_dict['generator_state_dict'])
            self.discriminator.load_state_dict(saved_state_dict['discriminator_state_dict'])
        print('Loading model from %s' % save_model_file)

    @torch.no_grad()
    def process(self):
        self.model.eval()
        latent_z, _, _, _, q, feat_x, gnn_z, _ = self.model(self.X, self.adj_norm, mask=False)
        return latent_z.cpu().numpy(), q.cpu().numpy(), feat_x.cpu().numpy(), gnn_z.cpu().numpy()

    @torch.no_grad()
    def recon(self):
        self.model.eval()
        _, _, _, de_feat, _, _, _, _ = self.model(self.X, self.adj_norm, mask=False)
        from sklearn.preprocessing import StandardScaler
        return StandardScaler().fit_transform(de_feat.cpu().numpy())


def target_distribution(batch):
    weight = (batch ** 2) / torch.sum(batch, 0)
    return (weight.t() / torch.sum(weight, 1)).t()


def reconstruction_loss(decoded, x):
    return torch.nn.functional.mse_loss(decoded, x)


def gcn_loss(preds, labels, mu, logvar, n_nodes, norm):
    cost = norm * F.binary_cross_entropy_with_logits(preds, labels)
    KLD = -0.5 / n_nodes * torch.mean(torch.sum(
        1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1))
    return cost + KLD


def efficient_mmd_loss(X, Y, generator, batch_size=32):
    return fisher_mmd(X, Y, generator)
