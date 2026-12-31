import torch
import torch.nn as nn
import math
from models.attention import MultiHeadSelfAttention, SDPA
import torch.nn.functional as F
from utils.utils import inverse_sigmoid

def _get_activation_fn(activation):
    if activation == "relu":
        return nn.ReLU()
    if activation == "gelu":
        return nn.GELU()
    if activation == "glu":
        return nn.GLU()
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

def _get_attention_fn(attention, d_model, n_heads, dropout,cro=False):
    if attention == 'SDPA':
        return SDPA(d_model=d_model, n_heads=n_heads, dropout=dropout)
    if attention == 'OriginMHA':
        return MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
    raise RuntimeError(F"attention should be MHA/DeformableMHA, not {attention}.")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return x


class PositionWiseFeedforward(nn.Module):
    def __init__(self, d_model, pf_dim, dropout, activation):
        super().__init__()
        self.FFN = nn.Sequential(
            nn.Conv1d(d_model, pf_dim, 1),
            _get_activation_fn(activation),
            nn.Dropout(dropout),
            nn.Conv1d(pf_dim, d_model, 1)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.FFN(x)
        x = x.permute(0, 2, 1)

        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=64, pf_dim=64, dropout=0.1,
                 n_heads=8, activation='gelu', attention='MHA'):
        super().__init__()
        self.attention = attention
        self.self_attn = _get_attention_fn(attention, d_model, n_heads, dropout)
        self.FFN = PositionWiseFeedforward(d_model, pf_dim, dropout, activation)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, src, src_key_padding_mask=None,freqs_cis=None):

        if self.attention == 'MHA':
            src = src + self.dropout1(
                self.self_attn(query=src, key=src, value=src, key_padding_mask=src_key_padding_mask)[0])
        else:
            src = src + self.dropout1(
                self.self_attn(Q=src, K=src, V=src,  mask=src_key_padding_mask, freqs_cis=freqs_cis))
        src = self.ln1(src)

        src = self.ln2(src + self.dropout2(self.FFN(src)))

        return src


class TransformerEncoder(nn.Module):

    def __init__(self, config):
        super(TransformerEncoder, self).__init__()
        self.Embeddings = nn.Embedding(config['vocab_size'], config['d_model'])
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(d_model=config['d_model'],
                                     activation=config['activation'],
                                     pf_dim=config['d_model'],
                                     n_heads=config['n_head'],
                                     dropout=config['dropout'],
                                     attention=config['attention'])
             for _ in range(config['n_layer'])])


    def forward(self, drug_f, padding_mask, freqs_cis):
        drug_f = self.Embeddings(drug_f)
        for layer in self.layers:
            drug_f = layer(src=drug_f, src_key_padding_mask=padding_mask, freqs_cis=freqs_cis)
        return drug_f

class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=64, pf_dim=64, dropout=0.1,
                 n_heads=8, activation='gelu', attention='MHA'):
        super().__init__()

        self.n_heads = n_heads
        self.self_attn = _get_attention_fn(attention, d_model, n_heads, dropout, cro=False)
        self.cross_attn = MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.FFN = PositionWiseFeedforward(d_model, pf_dim, dropout, activation)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)


    def forward(self, tgt, src, self_attn_mask, cross_attn_mask, freqs_cis=None, cf=False, cross_attn_bias=None, return_cross_update=False):
        tgt = self.ln1(tgt + self.dropout1(self.self_attn(tgt, tgt, tgt, self_attn_mask, freqs_cis)))
        tgt_cross, attention_map = self.cross_attn(
            tgt, src, src, cross_attn_mask, self_attn=False, attn_bias=cross_attn_bias
        )
        cross_update = tgt_cross
        tgt = self.ln2(tgt + self.dropout2(tgt_cross))
        tgt = self.ln3(tgt + self.dropout3(self.FFN(tgt)))

        if return_cross_update:
            return tgt, attention_map, cross_update
        return tgt, attention_map

class TransformerDecoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model=config['d_model'],
                                     activation=config['activation'],
                                     pf_dim=config['d_model'],
                                     n_heads=config['n_head'],
                                     dropout=config['dropout'],
                                     attention=config['attention'])
             for _ in range(config['n_layer'])])

    def forward(self, src, tgt, self_attn_mask=None, cross_attn_mask=None, freqs_cis=None, cf=False, cross_attn_bias=None, return_cross_update=False):
        cross_update = None
        for layer in self.layers:
            if return_cross_update:
                tgt, attention_map, cross_update = layer(
                    tgt, src, self_attn_mask, cross_attn_mask, freqs_cis, cf,
                    cross_attn_bias=cross_attn_bias,
                    return_cross_update=True,
                )
            else:
                tgt, attention_map = layer(
                    tgt, src, self_attn_mask, cross_attn_mask, freqs_cis, cf,
                    cross_attn_bias=cross_attn_bias,
                )
        if return_cross_update:
            return tgt, attention_map, cross_update
        return tgt, attention_map
