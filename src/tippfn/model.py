"""TipPFN row-column transformer.

Each time step (row) of a padded sequence carries a set of cells (columns):
``max_num_actions`` target columns, followed by ``num_id_features`` id columns
(episode id, time) and ``max_num_features`` observed feature columns. Every cell
is embedded to its own token. A block alternates attention across the columns of
a row with attention across the rows of a column, followed by an MLP. Target
cells that the model must predict are masked to zero after embedding, and a
linear readout on the target tokens returns one value per quantile level.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


@dataclass
class TipPFNConfig:
    """Architecture hyperparameters; the defaults are those of the paper model."""

    d_model: int = 1280
    d_output: int = 99
    num_layers: int = 8
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1
    causal_eps: float = 1e-6
    num_id_features: int = 2
    max_num_features: int = 20
    max_num_actions: int = 16
    max_sequence_length: int = 512

    @property
    def num_feature_columns(self) -> int:
        return self.num_id_features + self.max_num_features


def _mask_to_bias(allowed: Tensor, dtype: torch.dtype) -> Tensor:
    """Turn a boolean ``allowed`` mask into an additive attention bias.

    Uses the dtype's most negative finite value rather than ``-inf`` so that a
    query with no allowed keys gets uniform weights instead of NaNs.
    """
    zero = torch.zeros((), dtype=dtype, device=allowed.device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=allowed.device)
    return torch.where(allowed, zero, neg)


class Attention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        b, s, d = x.shape
        qkv = self.qkv_proj(x).view(b, s, 3, self.num_heads, d // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=dropout_p
        )
        return self.out_proj(out.transpose(1, 2).reshape(b, s, d))


class RowColumnBlock(nn.Module):
    """Pre-LN column attention, row attention and MLP, each with a residual."""

    def __init__(self, config: TipPFNConfig):
        super().__init__()
        d = config.d_model
        self.dropout = config.dropout
        self.column_attn = Attention(d, config.num_heads, config.dropout)
        self.row_attn = Attention(d, config.num_heads, config.dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d, config.mlp_ratio * d),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.mlp_ratio * d, d),
        )
        self.norm_cols = nn.LayerNorm(d)
        self.norm_rows = nn.LayerNorm(d)
        self.norm_mlp = nn.LayerNorm(d)

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        row_allowed: Tensor,
        column_valid_mask: Tensor,
    ) -> Tensor:
        """Apply the block.

        Args:
            x: Tokens ``[B, R, C, D]`` (rows, columns, model dim).
            valid_mask: ``[B, R]``, False for padded rows.
            row_allowed: ``[B, R, R]``, True where query row i may attend to row j.
            column_valid_mask: ``[B, C]``, False for unused column slots.
        """
        b, r, c, d = x.shape
        row_gate = valid_mask[:, :, None, None].to(x.dtype)
        col_gate = column_valid_mask[:, None, :, None].to(x.dtype)
        x = x * row_gate * col_gate

        # Column attention within each row; unused columns are never attended to
        # and stay zero. A batch item without any valid column keeps slot 0.
        keys_valid = column_valid_mask.clone()
        keys_valid[~keys_valid.any(dim=1), 0] = True
        col_bias = _mask_to_bias(keys_valid[:, None, None, :], x.dtype)
        col_bias = col_bias.expand(b, r, c, c).reshape(b * r, 1, c, c)
        cols = x.reshape(b * r, c, d)
        attended = self.column_attn(self.norm_cols(cols), col_bias)
        x = (cols + F.dropout(attended, self.dropout, self.training)).view(b, r, c, d)
        x = x * col_gate

        # Row attention within each column, restricted by the causal row mask.
        row_bias = _mask_to_bias(row_allowed[:, None], x.dtype)
        row_bias = row_bias.expand(b, c, r, r).reshape(b * c, 1, r, r)
        rows = x.permute(0, 2, 1, 3).reshape(b * c, r, d)
        attended = self.row_attn(self.norm_rows(rows), row_bias)
        rows = rows + F.dropout(attended, self.dropout, self.training)
        x = rows.view(b, c, r, d).permute(0, 2, 1, 3).contiguous()

        x = x + F.dropout(self.mlp(self.norm_mlp(x)), self.dropout, self.training)
        return x * col_gate * row_gate


class TipPFN(nn.Module):
    """Prior-data fitted network that predicts quantiles of masked target cells.

    The three positional embeddings are fixed random buffers drawn at
    initialisation; they are part of the state dict and must be loaded together
    with the trained weights.
    """

    def __init__(self, config: TipPFNConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.value_encoder = nn.Linear(1, d)
        self.target_encoder = nn.Linear(1, d)
        self.layers = nn.ModuleList(
            RowColumnBlock(config) for _ in range(config.num_layers)
        )
        self.readout = nn.Linear(d, config.d_output)
        self.register_buffer(
            "feature_pos_emb_x", torch.randn(config.num_feature_columns, d)
        )
        self.register_buffer("row_pos_emb", torch.randn(config.max_sequence_length, d))
        self.register_buffer(
            "feature_pos_emb_y", torch.randn(config.max_num_actions, d)
        )

    def row_attention_mask(
        self, ids: Tensor, valid_mask: Tensor, is_context_row: Tensor
    ) -> Tensor:
        """Boolean ``[B, R, R]`` mask of the rows each row may attend to.

        Context rows see all context rows. Query rows see all context rows and the
        strictly earlier rows of their own episode. Every row sees itself, and no
        row sees padding.
        """
        episode = ids[..., 0].float()
        time = ids[..., 1].float()
        self_attn = torch.eye(ids.shape[1], dtype=torch.bool, device=ids.device)
        same_episode = (episode[:, :, None] - episode[:, None, :]).abs() < 1e-9
        earlier = time[:, None, :] < time[:, :, None] - self.config.causal_eps

        is_context = is_context_row.bool()
        context_allowed = is_context[:, :, None] & (is_context[:, None, :] | self_attn)
        query_allowed = (~is_context)[:, :, None] & (
            is_context[:, None, :] | (same_episode & earlier) | self_attn
        )
        return (context_allowed | query_allowed) & valid_mask.bool()[:, None, :]

    def column_valid_mask(
        self, action_column_indices: Tensor, feature_column_indices: Tensor
    ) -> Tensor:
        """Boolean ``[B, C]`` mask of active columns in token order.

        A slot is active when its column index is non-negative; the id columns are
        always active.
        """
        ids_valid = torch.ones(
            (feature_column_indices.shape[0], self.config.num_id_features),
            dtype=torch.bool,
            device=feature_column_indices.device,
        )
        return torch.cat(
            [action_column_indices >= 0, ids_valid, feature_column_indices >= 0], dim=1
        )

    def forward(
        self,
        actions: Tensor,
        features: Tensor,
        mask: Tensor,
        ids: Tensor,
        valid_mask: Tensor,
        is_context_row: Tensor,
        action_column_indices: Tensor,
        feature_column_indices: Tensor,
    ) -> Tensor:
        """Predict quantiles for every target cell.

        Args:
            actions: Target values ``[B, R, max_num_actions]``.
            features: Observed features ``[B, R, max_num_features]``.
            mask: ``[B, R, max_num_actions]``, True for target cells to predict;
                their values are hidden from the model.
            ids: ``[B, R, num_id_features]`` (episode id, time), each scaled to
                [-1, 1] over the valid rows.
            valid_mask: ``[B, R]``, False for padded rows.
            is_context_row: ``[B, R]``, True for rows of context episodes.
            action_column_indices: ``[B, max_num_actions]``, >= 0 for active slots.
            feature_column_indices: ``[B, max_num_features]``, >= 0 for active
                slots.

        Returns:
            Raw quantile outputs ``[B, R, max_num_actions, d_output]``; these are
            not sorted (see :func:`tippfn.quantiles.sort_quantiles`).
        """
        b, r, _ = features.shape
        row_pos = self.row_pos_emb[:r, None, :]

        values = torch.cat([ids, features], dim=-1).unsqueeze(-1)
        feature_tokens = self.value_encoder(values) + self.feature_pos_emb_x + row_pos

        action_tokens = self.target_encoder(actions.unsqueeze(-1))
        action_tokens = action_tokens + row_pos + self.feature_pos_emb_y
        action_tokens = action_tokens.masked_fill(mask.unsqueeze(-1), 0.0)

        x = torch.cat([action_tokens, feature_tokens], dim=-2)
        valid_mask = valid_mask.bool()
        row_allowed = self.row_attention_mask(ids, valid_mask, is_context_row)
        column_valid = self.column_valid_mask(
            action_column_indices, feature_column_indices
        )

        for layer in self.layers:
            if self.training:
                x = checkpoint(
                    layer, x, valid_mask, row_allowed, column_valid, use_reentrant=False
                )
            else:
                x = layer(x, valid_mask, row_allowed, column_valid)

        return self.readout(x[:, :, : self.config.max_num_actions])
