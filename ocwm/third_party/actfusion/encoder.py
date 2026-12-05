"""Mixed convolution / dilated-window attention encoder of ActFusion (``src/model/attn.py``).

Excerpt of ``MixedConvAttModule`` and ``MixedConvAttentionLayer`` (Copyright (c) 2023 Dayoung Gong, MIT License, see
``LICENSE``). The code is copied unchanged except that the positional-embedding branches (``pos='rel'`` / ``'abs'``)
and the cross-attention decoder are omitted; OCWM uses ``pos='none'``, for which the computation and the parameter
names are those of the original.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def swish(x):
    return x * torch.sigmoid(x)


class MixedConvAttModule(nn.Module):  # for encoder
    def __init__(self, num_layers, num_f_maps, kernel_size, dropout_rate, time_emb_dim=None, pos='none', attn='dilated'):
        super(MixedConvAttModule, self).__init__()
        if pos != 'none':
            raise ValueError("this excerpt implements pos='none' only")

        if time_emb_dim is not None:
            self.time_proj = nn.Linear(time_emb_dim, num_f_maps)

        self.layers = nn.ModuleList([copy.deepcopy(
            MixedConvAttentionLayer(num_f_maps, kernel_size, 2 ** i, dropout_rate, pos=pos, attn=attn)
        ) for i in range(num_layers)])  # 2 ** i

    def forward(self, x, time_emb=None, feature_layer_indices=None, selected_idx=None, mask=None):

        if time_emb is not None:
            x = x + self.time_proj(swish(time_emb))[:, :, None]

        if feature_layer_indices is None:
            for layer in self.layers:
                x = layer(x)
            return x
        else:
            out = []
            for l_id, layer in enumerate(self.layers):
                x = layer(x, selected_idx, mask)
                if l_id in feature_layer_indices:
                    out.append(x)

            if len(out) > 0:
                out = torch.cat(out, 1)
            else:
                out = None

            return x, out


class MixedConvAttentionLayer(nn.Module):

    def __init__(self, d_model, kernel_size, dilation, dropout_rate, pos='none', attn='dilated'):
        super(MixedConvAttentionLayer, self).__init__()

        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dropout_rate = dropout_rate
        self.padding = (self.kernel_size // 2) * self.dilation

        assert (self.kernel_size % 2 == 1)

        self.conv_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=self.padding, dilation=dilation),
        )

        self.att_linear_q = nn.Conv1d(d_model, d_model, 1)
        self.att_linear_k = nn.Conv1d(d_model, d_model, 1)
        self.att_linear_v = nn.Conv1d(d_model, d_model, 1)

        self.ffn_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, 1),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 1),
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.InstanceNorm1d(d_model, track_running_stats=False)

        self.attn_indices = None

        self.pos = pos

    def get_attn_indices(self, l, device):

        attn_indices = []

        for q in range(l):
            s = q - self.padding
            e = q + self.padding + 1
            step = max(self.dilation // 1, 1)
            indices = [i + self.padding for i in range(s, e, step)]
            attn_indices.append(indices)

        attn_indices = np.array(attn_indices)

        self.attn_indices = torch.from_numpy(attn_indices).long()
        self.attn_indices = self.attn_indices.to(device)

    def attention(self, x, selected_idx=None, mask=None):

        if self.attn_indices is None:
            self.get_attn_indices(x.shape[2], x.device)
        else:
            if self.attn_indices.shape[0] < x.shape[2]:
                self.get_attn_indices(x.shape[2], x.device)

        flat_indices = torch.reshape(self.attn_indices[:x.shape[2], :], (-1,))

        x_q = self.att_linear_q(x)
        x_k = self.att_linear_k(x)
        x_v = self.att_linear_v(x)

        x_k = torch.index_select(
            F.pad(x_k, (self.padding, self.padding), 'constant', 0),
            2, flat_indices)
        x_v = torch.index_select(
            F.pad(x_v, (self.padding, self.padding), 'constant', 0),
            2, flat_indices)

        x_k = torch.reshape(x_k, (x_k.shape[0], x_k.shape[1], x_q.shape[2], self.attn_indices.shape[1]))
        x_v = torch.reshape(x_v, (x_v.shape[0], x_v.shape[1], x_q.shape[2], self.attn_indices.shape[1]))

        att = torch.einsum('n c l, n c l k -> n l k', x_q, x_k)

        padding_mask = torch.logical_and(
            self.attn_indices[:x.shape[2], :] >= self.padding,
            self.attn_indices[:x.shape[2], :] < att.shape[1] + self.padding
        )  # 1 keep, 0 mask

        att = att / np.sqrt(self.d_model)
        att = att + torch.log(padding_mask + 1e-6)
        att = F.softmax(att, 2)
        att = att * padding_mask

        r = torch.einsum('n l k, n c l k -> n c l', att, x_v)

        return r

    def forward(self, x, selected_idx=None, mask=None):

        x_drop = self.dropout(x)
        out1 = self.conv_block(x_drop)
        out2 = self.attention(x_drop, selected_idx, mask)
        out = self.ffn_block(self.norm(out1 + out2))

        return x + out
