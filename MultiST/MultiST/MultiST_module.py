import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from functools import partial


def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)
    return loss.mean()


def mmd_loss_jingxiangkernel(p, q, sigma=1.0):
    xx = torch.matmul(p, p.t())
    yy = torch.matmul(q, q.t())
    xy = torch.matmul(p, q.t())
    rx = xx.diagonal().unsqueeze(0).expand_as(xx)
    ry = yy.diagonal().unsqueeze(0).expand_as(yy)
    K = torch.exp(-(rx.t() + rx - 2 * xx) / (2 * sigma**2))
    L = torch.exp(-(ry.t() + ry - 2 * yy) / (2 * sigma**2))
    P = torch.exp(-(rx.t() + ry - 2 * xy) / (2 * sigma**2))
    return K.mean() + L.mean() - 2 * P.mean()


def _check_generator(X, Y, generator):
    fc = getattr(generator, "fc", None)
    if not (isinstance(fc, nn.Sequential) and len(fc) == 3 and isinstance(fc[0], nn.Linear)
            and isinstance(fc[1], nn.ReLU) and isinstance(fc[2], nn.Linear)):
        raise TypeError("generator.fc must be Sequential(Linear, ReLU, Linear)")
    if X.shape[1] != fc[0].in_features or Y.shape[1] != fc[0].in_features:
        raise ValueError(f"generator input dim is {fc[0].in_features}, got {tuple(X.shape)} and {tuple(Y.shape)}")
    return fc[0], fc[2]


def fisher_kernel(X, Y, generator):
    l1, l2 = _check_generator(X, Y, generator)
    W1, b1, W2 = l1.weight.detach(), l1.bias.detach(), l2.weight.detach()
    ax = X @ W1.t() + b1
    ay = Y @ W1.t() + b1
    rx, ry = (ax > 0).to(X.dtype), (ay > 0).to(Y.dtype)
    c = (W2 ** 2).sum(0)
    return W2.shape[0] * (F.relu(ax) @ F.relu(ay).t() + 1) + ((rx * c) @ ry.t()) * (X @ Y.t() + 1)


def normalized_fisher_kernel(X, Y, generator):
    kxy = fisher_kernel(X, Y, generator)
    nx = _fisher_sq_norm(X, generator).sqrt()
    ny = _fisher_sq_norm(Y, generator).sqrt()
    return kxy / (nx[:, None] * ny[None, :])


def _fisher_sq_norm(X, generator):
    l1, l2 = generator.fc[0], generator.fc[2]
    a = X @ l1.weight.detach().t() + l1.bias.detach()
    h, r = F.relu(a), (a > 0).to(X.dtype)
    W2 = l2.weight.detach()
    c = (W2 ** 2).sum(0)
    return W2.shape[0] * ((h * h).sum(1) + 1) + (r * c).sum(1) * ((X * X).sum(1) + 1)


def _fisher_stats(X, generator, normalize):
    l1 = generator.fc[0]
    a = X @ l1.weight.detach().t() + l1.bias.detach()
    h, r = F.relu(a), (a > 0).to(X.dtype)
    if normalize:
        w = _fisher_sq_norm(X, generator).rsqrt()[:, None]
    else:
        w = X.new_ones((X.shape[0], 1))
    return (w * h).mean(0), w.mean(), ((r * w).t() @ X) / X.shape[0], (r * w).mean(0)


def fisher_mmd(X, Y, generator, normalize=True):
    _check_generator(X, Y, generator)
    W2 = generator.fc[2].weight.detach()
    c = (W2 ** 2).sum(0)
    hx, ox, Bx, rx = _fisher_stats(X, generator, normalize)
    hy, oy, By, ry = _fisher_stats(Y, generator, normalize)
    return (W2.shape[0] * ((hx - hy).pow(2).sum() + (ox - oy) ** 2)
            + (c[:, None] * (Bx - By).pow(2)).sum()
            + (c * (rx - ry).pow(2)).sum())


def fisher_mmd_pairwise(X, Y, generator, normalize=True):
    k = normalized_fisher_kernel if normalize else fisher_kernel
    return k(X, X, generator).mean() + k(Y, Y, generator).mean() - 2 * k(X, Y, generator).mean()


def fisher_kernel_matrix_gan(X, Y, generator):
    return fisher_kernel(X, Y, generator)


def mmd_loss(X, Y, generator):
    return fisher_mmd(X, Y, generator)


def full_block(in_features, out_features, p_drop):
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.BatchNorm1d(out_features, momentum=0.01, eps=0.001),
        nn.ELU(),
        nn.Dropout(p=p_drop),
    )


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, dropout=0., act=F.relu):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.act = act
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, input, adj):
        input = F.dropout(input, self.dropout, self.training)
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        return self.act(output)


from torch_geometric.nn import GATConv
class GATEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4, dropout=0.2):
        super(GATEncoder, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.gat2(x, edge_index)
        return x


class InnerProductDecoder(nn.Module):
    def __init__(self, dropout, act=torch.sigmoid):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act

    def forward(self, z, mask=None):
        if mask is None:
            return self.act(z @ z.t())
        if mask.layout != torch.sparse_coo:
            mask = mask.to_sparse()
        idx = mask.coalesce().indices()
        return self.act(torch.sum(z[idx[0]] * z[idx[1]], axis=1))


class MMD_Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MMD_Generator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, z):
        return self.fc(z)


class MMD_Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(MMD_Discriminator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(x)


class MultiST_module(nn.Module):
    def __init__(
            self,
            input_dim,
            feat_hidden1=64,
            feat_hidden2=16,
            gcn_hidden1=64,
            gcn_hidden2=16,
            p_drop=0.2,
            alpha=1.0,
            dec_cluster_n=10,
            mask_rate=0.8,
            gcn_out_act='relu',
    ):
        super(MultiST_module, self).__init__()
        if gcn_out_act not in ('relu', 'linear'):
            raise ValueError("gcn_out_act must be 'relu' or 'linear'")
        self.input_dim = input_dim
        self.feat_hidden1 = feat_hidden1
        self.feat_hidden2 = feat_hidden2
        self.gcn_hidden1 = gcn_hidden1
        self.gcn_hidden2 = gcn_hidden2
        self.p_drop = p_drop
        self.alpha = alpha
        self.dec_cluster_n = dec_cluster_n
        self.latent_dim = self.gcn_hidden2 + self.feat_hidden2
        self.gcn_out_act = gcn_out_act

        self.encoder = nn.Sequential(
            full_block(self.input_dim, self.feat_hidden1, self.p_drop),
            full_block(self.feat_hidden1, self.feat_hidden2, self.p_drop)
        )
        self.decoder = GraphConvolution(self.latent_dim, self.input_dim, self.p_drop, act=lambda x: x)

        self.gc1 = GraphConvolution(self.feat_hidden2, self.gcn_hidden1, self.p_drop, act=F.relu)
        self.gc2 = GraphConvolution(self.gcn_hidden1, self.gcn_hidden2, self.p_drop,
                                    act=F.relu if gcn_out_act == 'relu' else (lambda x: x))
        self.dc = InnerProductDecoder(self.p_drop, act=lambda x: x)

        self.cluster_layer = Parameter(torch.Tensor(self.dec_cluster_n, self.latent_dim))
        torch.nn.init.xavier_normal_(self.cluster_layer.data)

        self.enc_mask_token = nn.Parameter(torch.zeros(1, input_dim))
        self._mask_rate = mask_rate
        self.criterion = self.setup_loss_fn(loss_fn='sce')

    def setup_loss_fn(self, loss_fn, alpha_l=3):
        if loss_fn == "mse":
            return nn.MSELoss()
        elif loss_fn == "sce":
            return partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError

    def encode(self, x, adj):
        feat_x = self.encoder(x)
        hidden1 = self.gc1(feat_x, adj)
        mu = self.gc2(hidden1, adj)
        logvar = torch.zeros_like(mu)
        return mu, logvar, feat_x

    def soft_assign(self, z):
        q = 1.0 / (1.0 + torch.sum(torch.pow(z.unsqueeze(1) - self.cluster_layer, 2), 2) / self.alpha)
        q = q.pow((self.alpha + 1.0) / 2.0)
        return (q.t() / torch.sum(q, 1)).t()

    def forward(self, x, adj, mask=False):
        if mask:
            _, x_in, (mask_nodes, _) = self.encoding_mask_noise(adj, x, self._mask_rate)
        else:
            x_in, mask_nodes = x, None

        mu, logvar, feat_x = self.encode(x_in, adj)
        z = torch.cat((feat_x, mu), 1)
        de_feat = self.decoder(z, adj)
        q = self.soft_assign(z)

        if mask_nodes is not None:
            loss = self.criterion(de_feat[mask_nodes], x[mask_nodes])
        else:
            loss = self.criterion(de_feat, x)
        return z, mu, logvar, de_feat, q, feat_x, mu, loss

    def encoding_mask_noise(self, adj, x, mask_rate=0.3):
        num_nodes = x.shape[0]
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(mask_rate * num_nodes)
        mask_nodes = perm[:num_mask_nodes]
        keep_nodes = perm[num_mask_nodes:]
        out_x = x.clone()
        out_x[mask_nodes] += self.enc_mask_token
        return adj, out_x, (mask_nodes, keep_nodes)


class MultiST_impute_module(MultiST_module):
    pass
