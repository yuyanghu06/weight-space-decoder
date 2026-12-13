"""Learn to write the familiar task wording before generating movement weights."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .expanded_generator import load_generator as load_movement
from .hybrid_text import ENCODER, REVISION, WIDTH, _encoder, embed_prompts
from .skill_collect import digest
from .skill_train import load_movements, save_movements

ROOT = Path(".runs/language263")
BASE = Path(".runs/retry592/camera/after.pt")
FORMAT = "so101-wording-v1"


@torch.no_grad()
def tokens(texts):
    """Keep contextual token features so opposite sides and action order remain visible."""
    tokenizer, encoder = _encoder()
    pieces = []
    for start in range(0, len(texts), 48):
        batch = tokenizer(texts[start:start + 48], padding=True, return_tensors="pt")
        hidden = encoder(**batch).last_hidden_state
        lengths = batch["attention_mask"].sum(1)
        pieces.extend(h[:int(n)] for h, n in zip(hidden, lengths, strict=True))
    return nn.utils.rnn.pad_sequence(pieces, batch_first=True)


class ReadWords(nn.Module):
    """Each output position attends to all the words of the request."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.project = nn.Linear(width, width * 2)
        self.mix = nn.Linear(width, width)
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                    nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, slots, source, mask):
        def heads(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.project(source).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(heads(self.query(slots)), heads(k), heads(v),
                                             attn_mask=mask[:, None, None, :])
        slots = slots + self.mix(out.transpose(1, 2).flatten(2))
        return slots + self.refine(slots)


class Wording(nn.Module):
    """Predict a sentence word by word in parallel, without a bank of descriptions."""

    def __init__(self, vocab, length, width=128, heads=4, depth=2):
        super().__init__()
        self.config = dict(vocab=vocab, length=length, width=width, heads=heads, depth=depth)
        self.positions = nn.Parameter(torch.randn(length, width) * .3)
        self.source = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, width), nn.GELU(),
                                    nn.LayerNorm(width))
        self.context = nn.Linear(width, width)
        self.read = nn.ModuleList(ReadWords(width, heads) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(vocab)))

    def forward(self, x):
        mask = x.ne(0).any(dim=-1)
        source = self.source(x)
        summary = (source * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        slots = self.positions[None] + self.context(summary)[:, None]
        for layer in self.read:
            slots = layer(slots, source, mask)
        return self.output(slots)

    def sentences(self, predictions):
        words = self.config["vocab"]
        return [" ".join(words[i] for i in row if i) for row in predictions.tolist()]


class Generator:
    def __init__(self, language, movement):
        self.language = language
        self.movement = movement

    @torch.inference_mode()
    def describe(self, prompts):
        x = tokens(prompts)
        scores = torch.stack([layer(x) for layer in self.language]).mean(0)
        return self.language[0].sentences(scores.argmax(-1))

    @torch.inference_mode()
    def generate_texts(self, prompts, *, include_descriptions=False):
        descriptions = self.describe(prompts)
        policies = self.movement.generate(embed_prompts(descriptions))
        if include_descriptions:
            return list(zip(policies, descriptions, strict=True))
        return policies


def load_generator(path, base=BASE):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["format"] != FORMAT or payload["encoder"] != ENCODER
            or payload["revision"] != REVISION or payload["movement_sha256"] != digest(base)):
        raise ValueError("Incompatible language or movement checkpoint")
    layers = []
    for state in payload.get("members", [payload.get("state")]):
        language = Wording(**payload["config"])
        language.load_state_dict(state, strict=True)
        layers.append(language.eval())
    return Generator(layers, load_movement(base))


def combine(members, output):
    """Average the word scores of independent fits before writing a single request."""
    payloads = [torch.load(p, weights_only=True, map_location="cpu") for p in members]
    common = {k: payloads[0][k] for k in ("format", "config", "encoder", "revision", "movement_sha256")}
    if any(p[k] != v for p in payloads for k, v in common.items()):
        raise ValueError("Different vocabulary, language architecture or movement model")
    with output.open("xb") as stream:
        torch.save(dict(**common, members=[p["state"] for p in payloads],
                        selection=[p["selection"] for p in payloads]), stream)


def export(checkpoint, prompt, output, base):
    model = load_generator(checkpoint, base)
    weights = model.generate_texts([prompt])[0]
    if output.exists():
        raise FileExistsError(output)
    save_movements(output, weights)
    if not torch.equal(weights, load_movements(output)):
        raise RuntimeError("Export changed the generated weights")


def training_text(root=ROOT):
    """Training descriptions supply the output words. The test file stays closed."""
    train, tune = [torch.load(root / f"{s}.pt", weights_only=True, map_location="cpu")
                   for s in ("train", "tune")]
    if (train["ids"] != tune["ids"] or len(set(train["ids"])) != 263
            or train["kinds"][0] != "canonical" or list(tune["kinds"]) != ["opening", "rewrite"]
            or any(len(row) != n for split, n in [(train, 16), (tune, 2)] for row in split["texts"])):
        raise ValueError("Incorrect language split or task order")
    prompts = [s for row in train["texts"] for s in row]
    validation = [s for row in tune["texts"] for s in row]
    labels = [row[0] for row in train["texts"]]
    # Copy the other exact phrases to keep the previously successful requests
    # intact. These examples contain no camera observations or movement labels.
    earlier = Path(".runs/expanded592/benchmark")
    rows = [r for name in ("fit", "new") for r in json.loads((earlier / f"{name}.json").read_text())["tasks"]]
    retained = [r["description"] for r in rows if all(t["methods"]["expanded"]["success"] for t in r["trials"])]
    if (len(retained) != 329 or len(set(prompts + validation + retained)) != 263 * 18 + 329
            or dict(zip(train["ids"], labels, strict=True)) !=
            {r["id"]: r["description"] for r in rows if r["description"] not in retained}):
        raise ValueError("Task descriptions differ from the earlier benchmark")
    return prompts + retained, [s for s in labels for _ in range(16)] + retained, validation, labels


def prepare():
    prompts, targets, validation, labels = training_text()
    vocab = [""] + sorted({w for line in targets for w in line.split()})
    ids = {w: i for i, w in enumerate(vocab)}
    y = nn.utils.rnn.pad_sequence([torch.tensor([ids[w] for w in s.split()]) for s in targets],
                                   batch_first=True)
    print("Encoding", len(prompts), "training and", len(validation), "tuning descriptions", flush=True)
    x = tokens(prompts + validation)
    print("Input and target sizes", x.shape, y.shape, "vocabulary", len(vocab), flush=True)
    return dict(vocab=vocab, x=x[:len(prompts)].clone(), y=y, tune=x[len(prompts):].clone(),
                goal=y[:len(labels) * 16:16].repeat_interleave(2, dim=0))


@torch.no_grad()
def evaluate(model, x, goal):
    model.eval()
    pred = torch.cat([model(batch).argmax(-1) for batch in x.split(192)])
    wrong = pred.ne(goal)
    return (~wrong.any(1)).cpu(), wrong.sum().item()


def train(device, folder, seed, width):
    folder.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(3)
    data = prepare()
    torch.manual_seed(seed)
    x, y, tune, goal = [data[k].to(device) for k in ("x", "y", "tune", "goal")]
    model = Wording(data["vocab"], y.shape[1], width=width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    counts = data["y"].flatten().bincount()
    weights = (counts.float().clamp(min=20) / 300).pow(-.4)
    weights[0] = .1
    weights = weights.to(device)
    originals = len(goal) // 2
    boundary = originals * 16
    controls = torch.cat((torch.arange(0, boundary, 16), torch.arange(boundary, len(y)))).to(device)
    indices = torch.cat((torch.arange(len(y)), controls.cpu()))
    best, stale, epoch = None, 0, 0
    checkpoint = dict(format=FORMAT, config=model.config, encoder=ENCODER,
                      revision=REVISION, movement_sha256=digest(BASE))
    while stale < 16:
        epoch += 1
        model.train()
        batches = indices[torch.randperm(len(indices))].to(device).split(128)
        losses = []
        for batch in batches:
            logits = model(x[batch])
            loss = F.cross_entropy(logits.flatten(0, 1), y[batch].flatten(), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.detach())
        good, errors = evaluate(model, tune, goal)
        exact, _ = evaluate(model, x[controls], y[controls])
        stats = dict(epoch=epoch, loss=float(torch.stack(losses).mean()), opening=int(good[::2].sum()),
                     rewrite=int(good[1::2].sum()), canonical=int(exact[:originals].sum()),
                     retained=int(exact[originals:].sum()), wrong_words=errors)
        score = (int(good.sum()) + int(exact.sum()), -errors)
        if best is None or score > best:
            best, stale = score, 0
            torch.save(dict(**checkpoint, state={k:v.cpu() for k,v in model.state_dict().items()},
                            selection=stats), folder / "best.pt")
        else:
            stale += 1
        if stale in (6, 11):
            for group in optimizer.param_groups:
                group["lr"] *= .4
        print(json.dumps(dict(**stats, stale=stale)), flush=True)
        if score[0] == len(good) + len(exact):
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    parser = commands.add_parser("train")
    parser.set_defaults(run=train)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--folder", type=Path, default=ROOT / "fit")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--width", default=128, type=int)
    merge = commands.add_parser("combine")
    merge.set_defaults(run=combine)
    merge.add_argument("output", type=Path)
    merge.add_argument("members", nargs="+", type=Path)
    write = commands.add_parser("export")
    write.set_defaults(run=export)
    write.add_argument("checkpoint", type=Path)
    write.add_argument("prompt")
    write.add_argument("output", type=Path)
    write.add_argument("--base", type=Path, default=BASE)
    args = vars(cli.parse_args())
    args.pop("run")(**args)
