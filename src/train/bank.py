import torch
from tqdm import trange

from src.data.augment import flip_volumes
from src.export import export_config, load_denoiser
from src.rng import randint
from src.sampling.sampler import sample_patch


class Bank:
    """Volumes of the frozen LR model that SR refines, each at the depth of a
    random real side crop. They are saved in the checkpoint."""

    def __init__(
        self, lr_bank, lr_export, side_samplers, generator, device, *, state=None
    ):
        """lr_bank: the settings section. Without a saved state it fills up."""
        self.refresh_every = lr_bank.refresh_every_steps
        self.side_samplers = side_samplers
        self.generator = generator
        self.device = device
        self.lr_config = export_config(lr_export)
        self.lr_model = load_denoiser(lr_export, self.lr_config).to(device)
        if state is None:
            entries = [
                self._draw_volume()
                for _ in trange(lr_bank.size, desc="LR bank", dynamic_ncols=True)
            ]
            volumes, origins, extents = zip(*entries)
            state = {
                "volumes": torch.stack(volumes),
                "depth_origins": torch.tensor(origins),
                "depth_extents": torch.tensor(extents),
                "next_index": 0,
            }
        # LR fractions [N, K, l, l, l] on the CPU, and per volume the source row
        # of its top and the height of its side image.
        self.volumes = state["volumes"]
        self.depth_origins = state["depth_origins"]
        self.depth_extents = state["depth_extents"]
        self.next_index = state["next_index"]

    def state_dict(self):
        return {
            "volumes": self.volumes,
            "depth_origins": self.depth_origins,
            "depth_extents": self.depth_extents,
            "next_index": self.next_index,
        }

    def refresh(self, step):
        """Replace the oldest volume every refresh_every_steps."""
        if not self.refresh_every or not step or step % self.refresh_every:
            return
        index = self.next_index
        volume, origin, extent = self._draw_volume()
        self.volumes[index] = volume
        self.depth_origins[index] = origin
        self.depth_extents[index] = extent
        self.next_index = (index + 1) % len(self.volumes)

    def draw(self, count):
        """Random volumes, flipped at random, on the device, and the depth
        origins and extents of their top rows."""
        indices = randint(len(self.volumes), (count,), self.generator)
        volumes = flip_volumes(self.volumes[indices].to(self.device), self.generator)
        return volumes, self.depth_origins[indices], self.depth_extents[indices]

    def sample(self, seed, origin, extent):
        """LR fractions of a new volume at a depth."""
        return sample_patch(
            self.lr_model,
            self.lr_config,
            self.device,
            seed=seed,
            origin=origin,
            extent=extent,
            probabilities=True,
        )

    def _draw_volume(self):
        choice = int(randint(len(self.side_samplers), (), self.generator))
        crop = self.side_samplers[choice].sample(1, self.generator)
        origin, extent = float(crop.depth_origins[0]), float(crop.depth_extents[0])
        seed = int(randint(2**62, (), self.generator))
        return self.sample(seed, origin, extent), origin, extent
