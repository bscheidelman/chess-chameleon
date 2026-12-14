"""Refit the two endgame models from cached scored human decisions."""

import json

import torch

from endgame_policy import (
    ANCHOR_CONFIG, ANCHOR_PATH, MISTAKE_PATH, MISTAKE_SPEC,
    Anchor, MistakeHead, mistake_inputs, pack,
)
from scored_games import ROOT, read_scores


def train(model, inputs, targets, indices, *, epochs, batch_size, lr, decay):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    for _ in range(epochs):
        for batch in indices[torch.randperm(len(indices))].split(batch_size):
            logits = model(*(value[batch] for value in inputs))
            logp = logits.log_softmax(-1) if isinstance(model, Anchor) else logits
            loss = torch.nn.functional.nll_loss(logp, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def anchor_inputs(data):
    # Original training padded all batches to 90 legal moves. Even changing
    # masked padding alters float32 reductions and the fitted bias.
    x, base, mask, _ = data
    extra = max(0, 90 - mask.shape[1])
    pad = torch.nn.functional.pad
    return pad(x, (0, 0, 0, extra)), pad(base, (0, extra)), pad(mask, (0, extra))


def fit_endgame(rows, scores, anchor_indices, output_dir):
    """Keep original sample order for the anchor and scoring order for the head."""
    if any(row["split"] == "test" for row in rows):
        raise ValueError("Test decisions cannot be used for fitting")
    data = pack(rows, scores)
    targets = torch.tensor([score["target"] for score in scores])
    torch.manual_seed(118)
    anchor = train(Anchor(), anchor_inputs(data), targets, torch.as_tensor(anchor_indices),
                   epochs=14, batch_size=128, lr=.008, decay=.008)
    torch.manual_seed(517)
    head = train(MistakeHead(), mistake_inputs(rows, data, anchor), targets, torch.arange(len(rows)),
                 epochs=10, batch_size=256, lr=.003, decay=.03)
    output_dir.mkdir(exist_ok=True, parents=True)
    torch.save(dict(config=ANCHOR_CONFIG, model=anchor.state_dict()), output_dir / ANCHOR_PATH.name)
    torch.save(dict(spec=MISTAKE_SPEC, model=head.state_dict()), output_dir / MISTAKE_PATH.name)


def main():
    torch.set_num_threads(1)
    folder = ROOT / "optimization"
    sample = json.loads((folder / "sample.json").read_text())
    records = {i: data for i, data in read_scores(folder, sample)
               if sample[i]["split"] in ("development", "validation")}
    sample_ids = list(records)
    rows = [sample[i] for i in sample_ids]
    anchor_indices = sorted(range(len(rows)), key=sample_ids.__getitem__)
    fit_endgame(rows, list(records.values()), anchor_indices, ROOT / "refit")


if __name__ == "__main__":
    main()
