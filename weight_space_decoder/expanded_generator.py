"""One diffusion planner and recurrent weight writer for single and paired movements."""

import argparse
from pathlib import Path

import torch

from .generated_movement import flat_size, shapes, unpack
from .hybrid_decoder import GROUPS
from .hybrid_generator import HybridGenerator
from .hybrid_text import ENCODER, REVISION, WIDTH, embed_prompts
from .skill_train import save_movements, load_movements

FORMAT = 'so101-expanded-diffusion-ar-v1'
RETRY_FORMAT = 'so101-expanded-diffusion-ar-retry-v1'


def pack(values):
    return torch.cat([v.flatten(1) for v in values.values()], 1)


def coordinates(flat, inverse=False):
    """Use logarithms for positive quantities and center the tail on the predicted pickup."""
    w = unpack(flat)
    y = w['pickup.y_mean']
    start = torch.cat((y[:, 32, :4], y[:, 61]), dim=1)
    w['transfer.center'] = w['transfer.center'] + (start if inverse else -start)
    for key in ('pickup.x_scale', 'pickup.y_scale', 'transfer.scale'):
        v = w[key]
        w[key] = v.clamp(-14, 15).exp() if inverse else v.log()
    return pack(w)


class ExpandedGenerator(HybridGenerator):
    """The last two plan values predict wrist feedback and continuation respectively."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer('feedback_mean', torch.zeros(flat_size(True)))
        self.register_buffer('feedback_units', torch.ones(flat_size(True)))
        self.register_buffer('position', (torch.arange(WIDTH) % 2 * 2 - 1).float() * .45)

    def condition_text(self, embeddings, second):
        return self.normalize(embeddings) + second[:, None] * self.position

    def segment_plan(self, embeddings, second):
        text = self.condition_text(embeddings, second)
        noise = self.initial_noise.expand(len(text), -1)
        return self.planner.sample(text, noise, self.config['steps'])

    def denormalize(self, plan, values):
        # The two target formats have very different units. Interpolate the
        # training statistics continuously from predicted feedback strength.
        feedback = (32. * plan[:, -2:-1]).sigmoid()
        base = self.decoder.mean + self.decoder.units * values
        corrected = self.feedback_mean + self.feedback_units * values
        return coordinates(torch.lerp(base, corrected, feedback), inverse=True)

    def decode(self, plan):
        return self.denormalize(plan, self.decoder.normalized(plan))

    @torch.inference_mode()
    def generate(self, embeddings):
        first = self.encode(embeddings)
        one = self.decode(first)
        indices = (first[:, -1] > 0).nonzero().flatten()
        result = [v[None] for v in one]
        if len(indices):
            second = self.segment_plan(embeddings[indices], embeddings.new_ones(len(indices)))
            for idx, part in zip(indices.tolist(), self.decode(second), strict=True):
                result[idx] = torch.stack((one[idx], part))
        return result


def save_generator(model, path):
    version = RETRY_FORMAT if 'camera' in model.config else FORMAT
    torch.save(dict(format=version, config=model.config, encoder=ENCODER, revision=REVISION,
                    schema=shapes(True), groups=GROUPS, state=model.state_dict()), path)


def load_generator(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('format') not in (FORMAT, RETRY_FORMAT) or payload['schema'] != shapes(True)
            or payload['groups'] != GROUPS or payload['encoder'] != ENCODER
            or payload['revision'] != REVISION):
        raise ValueError('Incompatible expanded generator')
    cls = ExpandedGenerator
    if payload['format'] == RETRY_FORMAT:
        # Earlier experimental readouts used different feature formulas.
        if not isinstance(payload['config'].get('camera'), bool):
            raise ValueError('Missing retry generator configuration')
        from .retry_generator import RetryGenerator
        cls = RetryGenerator
    with torch.device('meta'):
        model = cls(**payload['config'])
    model.load_state_dict(payload['state'], strict=True, assign=True)
    return model.eval()


def generate(checkpoint, prompt, output):
    model = load_generator(checkpoint)
    weights = model.generate(embed_prompts([prompt]))[0]
    if output.exists():
        raise FileExistsError(output)
    save_movements(output, weights)
    if not torch.equal(load_movements(output), weights):
        raise RuntimeError('Exported weights changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('prompt')
    parser.add_argument('output', type=Path)
    torch.set_num_threads(2)
    generate(**vars(parser.parse_args()))
