import torch

from tippfn.weights import from_pretrained, load_config, save_model


def test_save_and_load_roundtrip(tmp_path, model, batch):
    save_model(model, tmp_path, provenance={"note": "test"})
    assert load_config(tmp_path) == model.config

    loaded = from_pretrained(tmp_path)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name
    with torch.no_grad():
        assert torch.equal(loaded(**batch), model(**batch))
