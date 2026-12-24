import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
from tqdm import tqdm

from src.config.schema import LATENT_CHANNELS, RESAMPLE_ROUNDS
from src.device import gpu_amp
from src.export import build_diffusion
from src.model.denoiser import Denoiser3D
from src.rng import make_generator, randn
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.plan import build_tile_window, choose_margin, make_plan


class Predictor:
    """A stage's denoiser on its device, in fp16 on GPUs, and its schedule."""

    def __init__(self, model, config, device):
        self.model = model
        self.diffusion = build_diffusion(config)
        self.device = device
        self.num_phases = config.data.num_phases

    def __call__(self, noisy, transition, latent, rows, **inputs):
        """The clean prediction of the z `rows` of a tile; zero in the others."""
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=gpu_amp(self.device)
        ):
            logits = self.model.predict_logits(
                noisy[:, :, rows], transition, latent, **inputs
            )
        prediction = torch.zeros_like(noisy)
        prediction[:, :, rows] = Denoiser3D.decode(logits.float())
        return prediction


class TileSampler:
    """Reverse diffusion of one volume over a tile plan: every step predicts
    each tile, blends the overlaps (MultiDiffusion) and steps the shared state.

    inputs(tile) gives the denoiser inputs of a tile (src/sampling/inputs.py)
    and guide its DPS step (src/sampling/guidance.py). The state and the blend
    sums stay in RAM, or on the GPU with storage "cuda"."""

    def __init__(
        self,
        predictor,
        plan,
        inputs,
        *,
        seed,
        guide=None,
        probabilities=False,
        storage="cpu",
    ):
        self.predictor = predictor
        self.plan = plan
        self.inputs = inputs
        self.guide = guide
        self.generator = make_generator(
            torch.randint(2**63 - 1, ()) if seed is None else seed
        )
        # RePaint resampling: with anchors, each guided step runs this many times.
        self.rounds = RESAMPLE_ROUNDS if guide is not None and guide.has_anchors else 1
        self.noise_thread = ThreadPoolExecutor(1)
        device = predictor.device if storage == "cuda" else torch.device("cpu")
        phases = predictor.num_phases
        # An fp16 state scored the same but cut the measured peak memory by only 1-2%.
        self.state = torch.empty((1, phases, *plan.region_shape), device=device)
        for tile in plan.tiles:
            part = self.state[..., *tile.target]
            part.copy_(randn(part.shape, self.generator, device))
        self.slab = _BlendSlab(plan, phases, device, guided=guide is not None)
        self.windows = {}
        if probabilities:
            self.output = torch.empty((phases, *plan.output_shape))
        else:
            self.output = torch.empty(plan.output_shape, dtype=torch.uint8)

    @torch.no_grad()
    def run(self, progress=False):
        """The labels uint8 (D, H, W), or with probabilities the phase fractions
        float32 (K, D, H, W), on the CPU."""
        steps = range(self.predictor.diffusion.timesteps)[::-1]
        for transition in tqdm(steps, desc="Generate", disable=not progress):
            self.step(transition)
        return self.output

    def step(self, transition):
        """Take the state from x_t+1 to x_t; the last step, t = 0, writes the
        output instead."""
        for round_index in range(self.rounds if transition else 1):
            if round_index:
                self._add_noise_back(transition)
            self._denoise(transition)

    def _denoise(self, transition):
        plan = self.plan
        latent = randn((1, LATENT_CHANNELS), self.generator, self.predictor.device)
        # One z layer of tiles at a time. Where the next one starts, no later
        # tile reads the rows before it, so those are finished.
        ends = (*plan.tile_starts[0][1:], plan.region_shape[0])
        tiles_per_layer = plan.tile_count // len(ends)
        for layer, end in enumerate(ends):
            first = layer * tiles_per_layer
            layer_tiles = range(first, first + tiles_per_layer)
            # The CPU draws the noise while the GPU predicts.
            noise = self.noise_thread.submit(
                self._draw_noise, layer_tiles, end, transition
            )
            guides = [self._predict(i, transition, latent) for i in layer_tiles]
            for index, guide in zip(layer_tiles, guides, strict=True):
                self._finish(plan.tiles[index], guide, end, transition, noise.result())

    def _draw_noise(self, tiles, end, transition):
        """The noise that _finish takes for these tiles, in that order."""
        noise = deque()
        if transition == 0:
            return noise
        for index in tiles:
            anchored = self.guide is not None and self.guide.anchors_per_tile[index]
            for part, _ in self._finished_parts(self.plan.tiles[index], end):
                shape = self.state[..., *part].shape
                # _replace_anchored takes noise of its own.
                draws = 2 if anchored else 1
                noise.extend(randn(shape, self.generator) for _ in range(draws))
        return noise

    def _predict(self, index, transition, latent):
        """Add a tile's prediction to the blend sums; returns its guide."""
        predictor, tile = self.predictor, self.plan.tiles[index]
        noisy = self.state[..., *tile.source].to(predictor.device)
        inputs = self.inputs(tile)
        guide = guide_step = None
        if self.guide is not None and transition:
            guide = self.guide(index, tile, transition)
        if guide is None:
            prediction = predictor(noisy, transition, latent, **inputs)
        else:
            prediction, guide_step = guide(predictor, noisy, transition, latent, inputs)
        if tile.blend_widths not in self.windows:
            self.windows[tile.blend_widths] = build_tile_window(
                tile, self.plan.overlap, predictor.device
            )
        window = self.windows[tile.blend_widths]
        self.slab.add(tile, window, prediction, guide_step)
        return guide

    def _finished_parts(self, tile, end):
        """Where the tile owns the result: in its target, from its first row to
        `end`; in parts that are contiguous in the slab."""
        return self.slab.split((slice(tile.source[0].start, end), *tile.target[1:]))

    def _finish(self, tile, guide, end, transition, noise):
        """Step the state, or write the output, where the tile owns the result."""
        slab = self.slab
        for part, slab_part in self._finished_parts(tile, end):
            weight = slab.weight[..., *slab_part]
            clean = slab.prediction[..., *slab_part] / weight
            if transition == 0:
                _write_output(self.output, part, clean, self.plan.margin)
            else:
                current = self.state[..., *part]
                previous = self.predictor.diffusion.sample_posterior(
                    current, clean, transition, noise.popleft().to(current.device)
                )
                if slab.guide_step is not None:
                    previous = previous - slab.guide_step[..., *slab_part] / weight
                if guide is not None and guide.image is not None:
                    previous = self._replace_anchored(
                        previous, guide, tile, part, transition, noise.popleft()
                    )
                self.state[..., *part] = previous
            slab.clear(slab_part)

    def _replace_anchored(self, previous, guide, tile, part, transition, noise):
        """RePaint: anchored voxels of x_t take the anchor noised to step t."""
        in_tile = tuple(
            slice(region.start - source.start, region.stop - source.start)
            for region, source in zip(part, tile.source, strict=True)
        )
        image = guide.image[..., *in_tile].to(previous.device)
        mask = guide.mask[..., *in_tile].to(previous.device)
        known = self.predictor.diffusion.add_noise(
            image, transition, noise.to(previous.device)
        )
        return torch.where(mask, known, previous)

    def _add_noise_back(self, transition):
        """x_t back to a fresh x_t+1 (the forward step q(x_t+1 | x_t))."""
        diffusion = self.predictor.diffusion
        alpha = float(diffusion.alphas[transition + 1])
        beta = float(diffusion.betas[transition + 1])
        noise = randn(self.state.shape, self.generator, self.state.device)
        self.state.mul_(math.sqrt(alpha)).add_(noise, alpha=math.sqrt(beta))


class _BlendSlab:
    """Weighted sums of overlapping tiles. Only one tile deep along z: a finished
    layer is cleared and its rows are reused for the next one."""

    def __init__(self, plan, num_phases, device, guided):
        shape = (plan.tile_shape[0], *plan.region_shape[1:])
        self.weight = torch.zeros((1, 1, *shape), device=device)
        self.prediction = torch.zeros((1, num_phases, *shape), device=device)
        self.guide_step = torch.zeros_like(self.prediction) if guided else None

    def add(self, tile, window, prediction, guide_step):
        terms = [(self.prediction, prediction * window), (self.weight, window)]
        if guide_step is not None:
            terms.append((self.guide_step, guide_step * window))
        terms = [(total, values.to(total.device)) for total, values in terms]
        first = tile.source[0].start
        for (rows, *_), slab_part in self.split(tile.source):
            for total, values in terms:
                in_tile = values[:, :, rows.start - first : rows.stop - first]
                total[..., *slab_part].add_(in_tile)

    def split(self, region):
        """The parts of a region that are contiguous in the slab, each with its
        place there."""
        depth = self.weight.shape[2]
        rows, *plane = region
        start = rows.start
        while start < rows.stop:
            slab_start = start % depth
            stop = min(rows.stop, start + depth - slab_start)
            slab_rows = slice(slab_start, slab_start + stop - start)
            yield (slice(start, stop), *plane), (slab_rows, *plane)
            start = stop

    def clear(self, slab_part):
        for total in (self.weight, self.prediction, self.guide_step):
            if total is not None:
                total[..., *slab_part] = 0


def sample_patch(
    model, config, device, *, seed, origin, extent, low=None, probabilities=False
):
    """One volume of the training size, its top row at source row `origin` of a
    coating `extent` rows high; for SR it refines the LR fractions `low`."""
    patch = config.patch_size
    plan = make_plan((patch,) * 3, patch, choose_margin(config), overlap=0)
    depth = DepthPlacement(config, origin, extent)
    return TileSampler(
        Predictor(model, config, device),
        plan,
        TileInputs(config, plan, device, depth, low),
        seed=seed,
        probabilities=probabilities,
    ).run()


def _write_output(output, region, clean, margin):
    """Write the part of a region inside the output, without the margin."""
    source, target = [], []
    for part, size in zip(region, output.shape[-3:], strict=True):
        first, last = max(part.start, margin), min(part.stop, margin + size)
        if first >= last:
            return
        source.append(slice(first - part.start, last - part.start))
        target.append(slice(first - margin, last - margin))
    values = clean[..., *source]
    if output.ndim == 3:
        output[*target] = _pick_labels(values[0])
    else:
        output[:, *target] = _normalize_fractions(values)[0]


def _pick_labels(channels):
    """The argmax over the phases, in chunks that bound its int64 indices. max
    finds it about 20 times faster than argmax along the first axis."""
    shape = channels.shape[1:]
    labels = torch.empty(shape, dtype=torch.uint8)
    depth = max(1, 1024**2 // math.prod(shape[1:]))
    for start in range(0, shape[0], depth):
        layers = slice(start, start + depth)
        labels[layers] = channels[:, layers].max(0).indices.to(torch.uint8)
    return labels


def _normalize_fractions(clean):
    fractions = clean.add_(1).mul_(0.5).clamp_(0, 1)
    total = fractions.sum(1, keepdim=True).clamp_min_(torch.finfo(fractions.dtype).eps)
    return fractions.div_(total)
