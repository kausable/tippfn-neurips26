import torch

from tippfn.model import TipPFN

N_CTX, N_VALID = 12, 28


def predict(model: TipPFN, batch: dict) -> torch.Tensor:
    with torch.no_grad():
        return model(**batch)


def test_output_shape(model, batch):
    out = predict(model, batch)
    assert out.shape == (2, 32, model.config.max_num_actions, model.config.d_output)
    assert torch.isfinite(out).all()


def test_row_attention_mask(model, batch):
    allowed = model.row_attention_mask(
        batch["ids"], batch["valid_mask"], batch["is_context_row"]
    )[0]
    context, query = slice(0, N_CTX), slice(N_CTX, N_VALID)
    assert allowed[context, context].all()
    assert not allowed[context, query].any()
    assert allowed[query, context].all()
    assert torch.equal(
        allowed[query, query], torch.tril(torch.ones(16, 16, dtype=torch.bool))
    )
    assert not allowed[:, N_VALID:].any()


def test_query_rows_do_not_see_later_rows(model, batch):
    t = N_CTX + 6
    reference = predict(model, batch)
    batch["features"][:, t + 1 :] += torch.randn_like(batch["features"][:, t + 1 :])
    batch["actions"][:, t + 1 :] += 1.0
    changed = predict(model, batch)
    assert torch.equal(changed[:, : t + 1], reference[:, : t + 1])
    assert not torch.allclose(
        changed[:, t + 1 : N_VALID], reference[:, t + 1 : N_VALID]
    )


def test_masked_targets_and_inactive_columns_are_ignored(model, batch):
    reference = predict(model, batch)
    batch["actions"][batch["mask"]] = 123.0
    batch["features"][..., 5:] = torch.randn_like(batch["features"][..., 5:])
    batch["actions"][..., 3:] = torch.randn_like(batch["actions"][..., 3:])
    torch.testing.assert_close(predict(model, batch), reference)
