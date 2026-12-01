import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo
    import numpy as np
    import torch

    from tippfn import TipPFN, TipPFNConfig, from_pretrained
    from tippfn.inference import predict
    from tippfn.plotting import plot_prediction

    return (
        TipPFN,
        TipPFNConfig,
        from_pretrained,
        mo,
        np,
        os,
        plot_prediction,
        predict,
        torch,
    )


@app.cell
def _(TipPFN, TipPFNConfig, from_pretrained, os, torch):
    # The released weights come from the Hugging Face Hub (about 840 MB, cached
    # after the first run); TIPPFN_WEIGHTS_DIR points to a local copy instead.
    # TIPPFN_RANDOM_MODEL=1 uses a tiny untrained model to check the code path
    # without downloading; its predictions are meaningless.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (
        torch.float16 if device == "cuda" else None
    )  # fp16 on GPU, as in the paper
    if os.environ.get("TIPPFN_RANDOM_MODEL") == "1":
        torch.manual_seed(0)
        model = TipPFN(TipPFNConfig(d_model=32, num_layers=2, num_heads=4))
        model = model.to(device).eval()
    else:
        source = os.environ.get("TIPPFN_WEIGHTS_DIR", "kausable/tippfn-neurips26")
        model = from_pretrained(source, device=device).eval()
    print(f"model on {device}")
    return autocast, model


@app.cell
def _(mo, np):
    # The example of Figure 3b: a Rosenzweig-MacArthur predator-prey system
    # approaching a transcritical bifurcation (B-RM TC, sample 71 of the
    # v3-systems-bif evaluation set). The query is a window of W = 128 steps of
    # the signal x and 15 further observed variables, ending 30 steps before the
    # transition; the two context episodes of the same system, one that tips and
    # one that does not, also carry their RDTC.
    example = np.load(mo.notebook_dir() / "data" / "fig3b_example.npz")
    columns = [str(c) for c in example["columns"]]
    query = example["query"]  # [128, 17]: time, x, y, dynamic_0 ... dynamic_13
    context = [example["context_0"], example["context_1"]]  # [160, 18] each, + RDTC
    truth = example["truth"]  # true RDTC of the window and the 64 rows after it
    horizon, critical_index = int(example["horizon"]), int(example["critical_index"])
    return columns, context, critical_index, horizon, query, truth


@app.cell
def _(autocast, columns, context, horizon, model, predict, query):
    # Nowcast of the 128 observed rows and forecast of the next 64.
    prediction = predict(
        model, query, columns, context=context, horizon=horizon, autocast=autocast
    )
    prediction.median[-5:]  # RDTC median of the last forecast rows
    return (prediction,)


@app.cell
def _(columns, context, critical_index, plot_prediction, prediction, query, truth):
    fig, _axes = plot_prediction(
        prediction,
        query,
        columns,
        context=context,
        truth=truth,
        critical_index=critical_index,
        title="TipPFN on the Figure 3b example (B-RM TC)",
    )
    fig  # noqa: B018 (marimo shows the cell's last expression)
    return (fig,)


if __name__ == "__main__":
    app.run()
