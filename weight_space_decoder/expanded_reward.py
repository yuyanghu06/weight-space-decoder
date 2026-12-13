"""Optimize generated movement plans on paired, independently simulated starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import math
from multiprocessing import get_context
from pathlib import Path

import torch

from .expanded_generator import load_generator, save_generator
from .expanded_inputs import ROOT
from .expanded_trials import evaluate, evaluate_pair
from .hybrid_inputs import _load
from .hybrid_reward import _inputs
from .movement_reward import calibrate, paired_loss
from .skill_scene import BEHAVIORS


def examples(root, seed):
    old, validation = _inputs(root.parent)
    skills = _load(root / 'skills.pt')
    cache = _load(root / 'prompts.pt')
    vectors = torch.stack([cache[t['capability_description']] for t in skills['tasks']])
    lengths = [2 if t['behavior'] == 'sort' else 1 for t in skills['tasks']]
    first = torch.tensor([0] + lengths[:-1]).cumsum(0)
    fit = dict(tasks=old['tasks'] + skills['tasks'],
               embeddings=torch.cat((old['embeddings'], vectors)),
               x=torch.cat((old['x'], skills['x'][first, :2])))
    # Fresh physics for the new layouts. Keep the 24 legacy tuning tasks
    # entirely out of all parameter updates, including reward training.
    rng = torch.Generator().manual_seed(seed)
    groups = [[i for i, t in enumerate(fit['tasks']) if t.get('behavior') == key]
              for key in BEHAVIORS]
    extra = [g[i] for g in groups for i in torch.randperm(len(g), generator=rng)[:4]]
    tune = dict(tasks=validation['tasks'] + [fit['tasks'][i] for i in extra],
                embeddings=torch.cat((validation['embeddings'], fit['embeddings'][extra])))
    return fit, tune, [list(range(len(old['tasks'])))] + groups


def simulate(job):
    task, seed, arrays = job
    policies = [torch.from_numpy(a) for a in arrays]
    results = (evaluate(task, seed, policies[0]),) if len(arrays) == 1 else evaluate_pair(task, seed, *policies)
    for row in results:
        if not math.isfinite(row['reward']) or row['reward'] * (1 if row['success'] else -1) <= 0:
            raise ValueError('Every failure must earn a negative reward and every success a positive one')
    return dict(id=task['id'], seed=seed, results=results)


def scores(rows):
    outcomes = [r for t in rows for r in t['results']]
    return dict(attempts=len(outcomes), successes=sum(int(r['success']) for r in outcomes),
                mean_reward=sum(r['reward'] for r in outcomes) / len(outcomes))


def update(model, optimizer, fit, indices, base, reference, sigma, generator, pool):
    text = fit['embeddings'][indices]
    first = model.encode(text)
    second = model.segment_plan(text, text.new_ones(len(text)))
    plans = torch.stack((first, second), dim=1)
    noise = torch.randn(plans.shape, generator=generator)
    with torch.no_grad():
        candidates = torch.stack((plans + sigma * noise, plans - sigma * noise), dim=1)
        weights = model.decode(candidates.flatten(0, 2)).reshape(len(indices), 2, 2, -1)
        lengths = 1 + (candidates[:, :, 0, -1] > 0).long()
        jobs = [(fit['tasks'][idx], base + j,
                 [weights[j, k, :int(lengths[j, k])].numpy().copy() for k in range(2)])
                for j, idx in enumerate(indices)]
        pairs = list(pool.map(simulate, jobs))
        rewards = torch.tensor([[r['reward'] for r in p['results']] for p in pairs])
        # Ignore perturbations to a second movement that was never executed.
        noise[:, 1] *= (lengths.max(1).values > 1).float()[:, None]
    anchor = .5 * ((first - reference[indices]) / sigma).square().sum(1).mean()
    loss = paired_loss(plans.flatten(1), noise.flatten(1), sigma.repeat(2), rewards) + .02 * anchor
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.planner.out[-1].parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return pairs


def train(checkpoint, output, root=ROOT, seed=17, lr=1.e-6, patience=5, workers=4):
    output.mkdir(parents=True, exist_ok=False)
    fit, tune, groups = examples(root, seed)
    model = load_generator(checkpoint).eval().requires_grad_(False)
    head = model.planner.out[-1].requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    original = deepcopy(head.state_dict())
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        reference = model.encode(fit['embeddings'])
        sigma, exploration = calibrate(model, reference, fit['x'], rng, pan_rms=.015)
        if not torch.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError('Invalid exploration scale')
    step = stale = total = 0
    high = anchor = (-1, -math.inf)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool, (
            output / 'rollouts.jsonl').open('x') as log:
        while stale < patience:
            pairs = []
            if step:
                indices = [g[j] for g in groups for j in torch.randperm(len(g), generator=rng)[:2]]
                pairs = update(model, optimizer, fit, indices, 370_000_000 + total,
                               reference, sigma, rng, pool)
                total += len(pairs) * 2
            policies = model.generate(tune['embeddings'])
            jobs = [(t, 360_000_000 + j, [p.cpu().numpy().copy()])
                    for j, (t, p) in enumerate(zip(tune['tasks'], policies, strict=True))]
            results = list(pool.map(simulate, jobs))
            row = dict(step=step, **scores(results))
            if step == 0:
                baseline = row
            score = (row['successes'], row['mean_reward'])
            if score > high:
                best, high, state = row, score, deepcopy(head.state_dict())
            if score[0] > anchor[0] or (score[0] == anchor[0] and score[1] >= anchor[1] + 1.e-4):
                anchor, stale = score, 0
            else:
                stale += 1
            record = dict(**row, stale=stale, best=best['step'], fit=scores(pairs) if pairs else None)
            print(json.dumps(dict(**record, pairs=pairs, validation=results), allow_nan=False),
                  file=log, flush=True)
            print(record, flush=True)
            step += 1
    head.load_state_dict(state)
    save_generator(model, output / 'best.pt')
    changes = torch.cat([(v - original[k]).flatten() for k, v in state.items()])
    report = dict(checkpoint=str(checkpoint), baseline=baseline, last=row, best=best, fit_trials=total,
                  seed=seed, patience=patience, lr=lr, stop='tune_plateau', exploration=exploration,
                  changed_parameters=int(changes.count_nonzero()), trainable=changes.numel())
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1.e-6)
    torch.set_num_threads(2)
    train(**vars(parser.parse_args()))
