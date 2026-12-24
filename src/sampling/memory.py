import math
from dataclasses import dataclass

import psutil
import torch

STORAGES = ("auto", "cpu", "cuda")
USABLE_FRACTION = 0.8
FLOAT_BYTES = 4
# Measured on Apple silicon; tests/sampling/test_memory.py repeats it. The
# activation sizes overstate large MPS tiles about threefold, which is safe.
# Allocator blocks and kernels that do not grow with the volume.
MIN_ACTIVATION_BYTES = 256 * 1024**2
# The Metal allocator holds about 1.05 GiB once a tile exceeds 64^3 voxels.
MPS_HEAP_BYTES = 1280 * 1024**2
# Host memory a GPU runtime takes on its first generation.
HOST_RUNTIME_BYTES = 512 * 1024**2
# fp32 values held per voxel while one tile is processed.
BUFFER_VALUES_PER_PHASE, BUFFER_VALUES = 12, 4
FLUSH_VALUES_PER_PHASE, FLUSH_VALUES = 6, 4
ACTIVATION_VALUES_PER_CHANNEL = 12
# The DPS guide keeps the activations for its gradient.
GUIDE_VALUES_PER_CHANNEL = 28


@dataclass(frozen=True)
class MemoryEstimate:
    # stored_bytes (state and blend slab) sit on the GPU with storage "cuda" and
    # in RAM otherwise; device_bytes and host_bytes leave them out.
    device_bytes: int
    host_bytes: int
    tiles: int
    shape: tuple
    stored_bytes: int

    def device_total(self, storage):
        return self.device_bytes + (self.stored_bytes if storage == "cuda" else 0)

    def host_total(self, storage):
        return self.host_bytes + (self.stored_bytes if storage != "cuda" else 0)


def estimate_memory(config, plan, device, *, probabilities=False, guided=False):
    """Peak memory of generating plan with a stage's model; guided counts the
    gradient of the DPS guide."""
    num_phases = config.data.num_phases
    channels = config.model.generator.channels[0]
    region_voxels = math.prod(plan.region_shape)
    tile_voxels = math.prod(plan.tile_shape)
    output_voxels = math.prod(plan.output_shape)

    slab_voxels = plan.tile_shape[0] * math.prod(plan.region_shape[1:])
    slab_values = (2 if guided else 1) * num_phases + 1
    flush_values = FLUSH_VALUES_PER_PHASE * num_phases + FLUSH_VALUES
    stored = FLOAT_BYTES * (
        num_phases * region_voxels
        + slab_values * slab_voxels
        + flush_values * tile_voxels
    )

    activations = ACTIVATION_VALUES_PER_CHANNEL * FLOAT_BYTES * channels * tile_voxels
    working = max(MIN_ACTIVATION_BYTES, activations)
    working_values = BUFFER_VALUES_PER_PHASE * num_phases + BUFFER_VALUES
    if guided:
        working_values += GUIDE_VALUES_PER_CHANNEL * channels
    host = (FLOAT_BYTES * num_phases if probabilities else 1) * output_voxels
    # The noise of one layer of tiles, drawn ahead; anchored voxels take it twice.
    host += FLOAT_BYTES * (2 if guided else 1) * num_phases * slab_voxels
    if config.stage == "sr":
        # The coarse input is one more volume on the device; the LR fractions and
        # their padded copy stay in RAM.
        working_values += num_phases + channels
        cells = config.data.scale**3
        host += FLOAT_BYTES * num_phases * (output_voxels + region_voxels) // cells
    working += FLOAT_BYTES * working_values * tile_voxels

    if device.type == "cpu":
        device_bytes, host_bytes = 0, host + working
    else:
        if device.type == "mps":
            working = max(working, MPS_HEAP_BYTES)
        device_bytes, host_bytes = working, host + HOST_RUNTIME_BYTES
    return MemoryEstimate(
        device_bytes, host_bytes, plan.tile_count, plan.output_shape, stored
    )


def check_memory(estimate, device, storage):
    """Where to keep the state ("cpu" or "cuda") for a requested storage; raises
    MemoryError when the generation does not fit."""
    if storage not in STORAGES:
        raise ValueError(f"storage must be one of {', '.join(STORAGES)}.")
    is_cuda = device.type == "cuda"
    if storage == "cuda" and not is_cuda:
        raise ValueError("storage cuda requires a CUDA device.")
    gpu_budget = get_cuda_budget(device) if is_cuda else 0
    ram_budget = get_ram_budget()

    def count_ram(storage):
        # MPS and the CPU take the device memory from RAM as well.
        shared = 0 if is_cuda else estimate.device_total(storage)
        return estimate.host_total(storage) + shared

    if storage == "auto":
        fits_cuda = (
            is_cuda
            and estimate.device_total("cuda") <= gpu_budget
            and count_ram("cuda") <= ram_budget
        )
        storage = "cuda" if fits_cuda else "cpu"
    if is_cuda:
        _check_fits(estimate.device_total(storage), gpu_budget, "CUDA", estimate)
    _check_fits(count_ram(storage), ram_budget, "RAM", estimate)
    return storage


def get_ram_budget():
    return int(psutil.virtual_memory().available * USABLE_FRACTION)


def get_cuda_budget(device):
    free, _total = torch.cuda.mem_get_info(device)
    # The driver counts cached blocks as used, but this process can reuse them.
    reusable = max(
        0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    )
    return int((free + reusable) * USABLE_FRACTION)


def _check_fits(required, available, name, estimate):
    if required > available:
        size = "x".join(map(str, estimate.shape))
        raise MemoryError(
            f"estimated {name} memory {required / 1024**3:.2f} GiB exceeds the "
            f"available {available / 1024**3:.2f} GiB for a {size} output in "
            f"{estimate.tiles} tiles"
        )
