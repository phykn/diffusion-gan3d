from dataclasses import dataclass

from src.api import SuperResolutionAPI
from src.sampling.memory import MemoryEstimate


@dataclass(frozen=True)
class PipelineEstimate:
    low: MemoryEstimate
    high: MemoryEstimate

    @property
    def shape(self):
        return self.high.shape

    @property
    def tile_count(self):
        return self.low.tiles


class HighResolutionPipeline:
    """LR generation then SR refinement at the source resolution."""

    def __init__(self, weights, lr_weights=None, device=None):
        self.sr = SuperResolutionAPI(weights, device, lr_weights=lr_weights)
        self.lr = self.sr.lr

    @property
    def device(self):
        return self.lr.device

    @property
    def num_phases(self):
        return self.lr.num_phases

    @property
    def depth_extent(self):
        return self.lr.config.data.depth_extent

    def prepare_image(self, image):
        return self.lr.prepare_image(image)

    def estimate_memory(
        self,
        *,
        blocks=None,
        shape=None,
        anchors=(),
        fractions=None,
        profile=None,
        guidance=None,
    ):
        low = self.lr.estimate_memory(
            blocks=blocks,
            shape=shape,
            anchors=anchors,
            fractions=fractions,
            profile=profile,
            guidance=guidance,
            probabilities=True,
        )
        return PipelineEstimate(low, self.sr.estimate_memory(low.shape))

    def check_memory(self, estimate):
        self.lr.check_memory(estimate.low)
        self.sr.check_memory(estimate.high)

    def generate(self, *, seed=None, depth_origin=0.0, depth_extent=None, **options):
        depth = {"depth_origin": depth_origin, "depth_extent": depth_extent}
        coarse = self.lr.generate_probs(seed=seed, **depth, **options)
        return self.sr.refine(coarse, seed=seed, **depth)
