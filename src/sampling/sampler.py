import math

import torch
from tqdm import tqdm

from src.config.schema import LATENT_CHANNELS, RESAMPLE_ROUNDS
from src.device import gpu_amp
from src.model.denoiser import Denoiser3D
from src.rng import make_generator, randn
from src.sampling.plan import build_tile_window

BATCH_AND_CHANNELS = (slice(None), slice(None))


class Predictor:
    def __init__(self, model, diffusion, config, device):
        self.model = model
        self.diffusion = diffusion
        self.device = device
        self.num_phases = config.data.num_phases
        self.latent_channels = LATENT_CHANNELS
        self.amp = gpu_amp(device)

    def __call__(self, noisy, time, latent, rows, **inputs):
        """The clean prediction of the z `rows` of a tile; zero in the others."""
        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.amp
        ):
            logits = self.model.predict_logits(
                noisy[:, :, rows], time, latent, **inputs
            )
        prediction = torch.zeros_like(noisy, dtype=torch.float32)
        prediction[:, :, rows] = Denoiser3D.decode(logits.float())
        return prediction


class _BlendSlab:
    # Blend sums of overlapping tiles. Only one tile deep along z: a finished
    # layer is cleared and its rows are reused for the next one.
    def __init__(self, plan, num_phases, device, guided):
        shape = (plan.tile_shape[0], *plan.region_shape[1:])
        self.weight = torch.zeros((1, 1, *shape), device=device)
        self.prediction = torch.zeros((1, num_phases, *shape), device=device)
        self.guide_step = torch.zeros_like(self.prediction) if guided else None

    def add(self, tile, window, prediction, guide_step):
        weighted = [
            (self.prediction, prediction.float() * window),
            (self.weight, window),
        ]
        if guide_step is not None:
            weighted.append((self.guide_step, guide_step.float() * window))
        weighted = [(total, values.to(total.device)) for total, values in weighted]
        tile_start = tile.source[0].start
        for region, slab_region in self.split(tile.source):
            start, stop = region[0].start - tile_start, region[0].stop - tile_start
            for total, values in weighted:
                total[(*BATCH_AND_CHANNELS, *slab_region)].add_(
                    values[:, :, start:stop]
                )

    def split(self, region):
        depth = self.prediction.shape[2]
        start, stop = region[0].start, region[0].stop
        while start < stop:
            slab_start = start % depth
            end = min(stop, start + depth - slab_start)
            yield (
                (slice(start, end), *region[1:]),
                (slice(slab_start, slab_start + end - start), *region[1:]),
            )
            start = end

    def clear(self, slab_region):
        self.prediction[slab_region].zero_()
        self.weight[slab_region].zero_()
        if self.guide_step is not None:
            self.guide_step[slab_region].zero_()


class TileSampler:
    """Reverse diffusion of a whole tile plan: every step predicts each tile,
    blends the overlaps (MultiDiffusion) and steps the shared state."""

    def __init__(self, predictor):
        self.predictor = predictor

    @torch.no_grad()
    def sample(
        self,
        plan,
        *,
        seed,
        inputs,
        guide=None,
        probabilities=False,
        storage="cpu",
        progress=False,
        step_hook=None,
    ):
        predictor = self.predictor
        device = predictor.device
        num_phases = predictor.num_phases
        timesteps = predictor.diffusion.timesteps
        generator = make_generator(
            int(torch.randint(2**63 - 1, ())) if seed is None else seed
        )
        storage_device = device if storage == "cuda" else torch.device("cpu")
        tiles = plan.tiles
        # An fp16 state scored the same but cut the measured peak memory by only 1-2%.
        state = torch.empty((1, num_phases, *plan.region_shape), device=storage_device)
        for tile in tiles:
            shape = (1, num_phases, *(part.stop - part.start for part in tile.target))
            state[(*BATCH_AND_CHANNELS, *tile.target)] = randn(
                shape, generator, storage_device
            )
        output = torch.empty(
            (num_phases, *plan.output_shape) if probabilities else plan.output_shape,
            dtype=torch.float32 if probabilities else torch.uint8,
        )
        slab = _BlendSlab(plan, num_phases, storage_device, guided=guide is not None)
        windows = {}
        # RePaint resampling: with anchors, each guided step runs RESAMPLE_ROUNDS times.
        rounds = RESAMPLE_ROUNDS if guide is not None and guide.has_anchors else 1
        with tqdm(total=timesteps, desc="Generate", disable=not progress) as bar:
            for transition in reversed(range(timesteps)):
                is_last_step = transition == 0
                for round_index in range(1 if is_last_step else rounds):
                    self._step(
                        state,
                        plan,
                        slab,
                        windows,
                        transition,
                        inputs,
                        guide,
                        output if is_last_step else None,
                        generator,
                    )
                    if round_index < rounds - 1 and not is_last_step:
                        self._noise_back(state, transition, generator)
                if step_hook is not None:
                    step_hook(transition)
                bar.update()
        return output

    def _step(
        self, state, plan, slab, windows, transition, inputs, guide, output, generator
    ):
        """One reverse step of every tile: state x_t+1 becomes x_t, or the last
        step writes the output."""
        predictor = self.predictor
        device = predictor.device
        tiles = plan.tiles
        time = torch.full((1,), transition, device=device, dtype=torch.long)
        latent = randn((1, predictor.latent_channels), generator, device)
        layer_start = 0
        layer_guides = []
        for index, tile in enumerate(tiles):
            noisy = state[(*BATCH_AND_CHANNELS, *tile.source)].to(device)
            tile_inputs = inputs(tile)
            tile_guide = None
            if guide is not None and output is None:
                tile_guide = guide(index, tile, transition)
            layer_guides.append(tile_guide)
            guide_step = None
            if tile_guide is None:
                prediction = predictor(noisy, time, latent, **tile_inputs)
            else:
                prediction, guide_step = tile_guide(
                    predictor, noisy, time, latent, tile_inputs
                )
            window_key = (tile.shape, tile.blend_widths)
            if window_key not in windows:
                windows[window_key] = build_tile_window(tile, plan.overlap, device)
            slab.add(tile, windows[window_key], prediction, guide_step)
            # Once the next z layer starts, no later tile reads this one.
            next_z = (
                tiles[index + 1].source[0].start
                if index + 1 < len(tiles)
                else plan.region_shape[0]
            )
            if next_z != tile.source[0].start:
                self._finish_layer(
                    state,
                    plan,
                    tiles[layer_start : index + 1],
                    layer_guides,
                    slab,
                    transition,
                    next_z,
                    output,
                    generator,
                )
                layer_start = index + 1
                layer_guides = []

    def _noise_back(self, state, transition, generator):
        """x_t back to a fresh x_t+1 (the forward step q(x_t+1 | x_t))."""
        diffusion = self.predictor.diffusion
        alpha = float(diffusion.alphas[transition + 1])
        beta = float(diffusion.betas[transition + 1])
        noise = randn(state.shape, generator, state.device)
        state.mul_(math.sqrt(alpha)).add_(noise, alpha=math.sqrt(beta))

    def _finish_layer(
        self, state, plan, tiles, guides, slab, transition, stop, output, generator
    ):
        diffusion = self.predictor.diffusion
        for tile, tile_guide in zip(tiles, guides, strict=True):
            finished = (slice(tile.source[0].start, stop), *tile.target[1:])
            for region, slab_region in slab.split(finished):
                slab_region = (*BATCH_AND_CHANNELS, *slab_region)
                weights = slab.weight[slab_region]
                clean = slab.prediction[slab_region] / weights
                if output is None:
                    state_region = (*BATCH_AND_CHANNELS, *region)
                    current = state[state_region]
                    noise = randn(current.shape, generator, current.device)
                    previous = diffusion.sample_posterior(
                        current, clean, transition, noise
                    )
                    if slab.guide_step is not None:
                        previous = previous - slab.guide_step[slab_region] / weights
                    if tile_guide is not None and tile_guide.image is not None:
                        previous = _replace_anchored(
                            diffusion,
                            previous,
                            tile_guide,
                            tile,
                            region,
                            transition,
                            generator,
                        )
                    state[state_region] = previous
                else:
                    _write_output(output, region, clean, plan.offsets)
                slab.clear(slab_region)


def _replace_anchored(
    diffusion, previous, tile_guide, tile, region, transition, generator
):
    """RePaint: anchored voxels of x_t take the anchor noised to step t."""
    local = tuple(
        slice(part.start - source.start, part.stop - source.start)
        for part, source in zip(region, tile.source, strict=True)
    )
    image = tile_guide.image[(*BATCH_AND_CHANNELS, *local)].to(previous.device)
    mask = tile_guide.mask[(*BATCH_AND_CHANNELS, *local)].to(previous.device)
    noise = randn(image.shape, generator, previous.device)
    states = torch.full((1,), transition, device=previous.device, dtype=torch.long)
    known = diffusion.mix_noise(image, states, noise)
    return torch.where(mask, known, previous)


def _write_output(output, region, clean, offsets):
    source, destination = [], []
    for part, size, offset in zip(region, output.shape[-3:], offsets, strict=True):
        first, last = max(part.start, offset), min(part.stop, offset + size)
        if first >= last:
            return
        source.append(slice(first - part.start, last - part.start))
        destination.append(slice(first - offset, last - offset))
    values = clean[(*BATCH_AND_CHANNELS, *source)]
    if output.ndim == 3:
        output[tuple(destination)] = _pick_labels(values.squeeze(0))
    else:
        fractions = _normalize_fractions(values).squeeze(0)
        output[(slice(None), *destination)] = fractions


def _pick_labels(channels):
    shape = channels.shape[1:]
    labels = torch.empty(shape, dtype=torch.uint8, device="cpu")
    depth = max(1, 1024**2 // math.prod(shape[1:]))
    for start in range(0, shape[0], depth):
        layers = slice(start, start + depth)
        labels[layers].copy_(channels[:, layers].argmax(0).to(torch.uint8))
    return labels


def _normalize_fractions(clean):
    fractions = clean.add_(1).mul_(0.5).clamp_(0, 1)
    total = fractions.sum(1, keepdim=True).clamp_min_(torch.finfo(fractions.dtype).eps)
    return fractions.div_(total)
