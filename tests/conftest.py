import pytest
import torch

from tippfn.model import TipPFN, TipPFNConfig

SMALL = TipPFNConfig(
    d_model=32, d_output=9, num_layers=2, num_heads=4, max_sequence_length=32
)


@pytest.fixture
def model() -> TipPFN:
    torch.manual_seed(0)
    return TipPFN(SMALL).eval()


@pytest.fixture
def batch() -> dict[str, torch.Tensor]:
    """One context episode (rows 0-11) and one query episode (rows 12-27), padded
    to 32 rows, with 3 active targets and 5 active features. The query RDTC
    column (target 0) is masked."""
    torch.manual_seed(1)
    b, r, a, f = 2, 32, SMALL.max_num_actions, SMALL.max_num_features
    n_ctx, n_valid = 12, 28
    time = torch.cat([torch.arange(n_ctx), torch.arange(n_valid - n_ctx)]).float()
    episode = (torch.arange(n_valid) >= n_ctx).float()
    ids = torch.zeros(b, r, 2)
    ids[:, :n_valid, 0] = episode * 2 - 1
    ids[:, :n_valid, 1] = time / time.max() * 2 - 1
    valid_mask = torch.zeros(b, r, dtype=torch.bool)
    valid_mask[:, :n_valid] = True
    is_context_row = torch.zeros(b, r, dtype=torch.bool)
    is_context_row[:, :n_ctx] = True
    actions = torch.zeros(b, r, a)
    actions[:, :n_valid, :3] = torch.randn(b, n_valid, 3)
    features = torch.zeros(b, r, f)
    features[:, :n_valid, :5] = torch.randn(b, n_valid, 5)
    mask = torch.zeros(b, r, a, dtype=torch.bool)
    mask[:, n_ctx:n_valid, 0] = True
    action_idx = torch.full((b, a), -1)
    action_idx[:, :3] = torch.arange(3)
    feature_idx = torch.full((b, f), -1)
    feature_idx[:, :5] = torch.arange(5)
    return dict(
        actions=actions,
        features=features,
        mask=mask,
        ids=ids,
        valid_mask=valid_mask,
        is_context_row=is_context_row,
        action_column_indices=action_idx,
        feature_column_indices=feature_idx,
    )
