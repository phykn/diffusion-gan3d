import pytest
import torch

import src.api
from src.api import LowResolutionAPI, SuperResolutionAPI
from src.config.schema import LATENT_CHANNELS
from src.data.depth import encode_depth
from src.rng import make_generator, randn
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.targets import FractionTarget


@pytest.fixture(scope="module")
def tiny_api(tiny_configs, random_export):
    return LowResolutionAPI(random_export(tiny_configs["lr"], "tiny_lr"), "cpu")


def test_scalar_and_tuple_shape_give_the_same_volume(tiny_api):
    by_size = tiny_api.generate(shape=24, seed=3)
    by_shape = tiny_api.generate(shape=(24, 24, 24), seed=3)
    assert by_size.shape == (24, 24, 24)
    assert torch.equal(by_size, by_shape)


def test_one_tile_is_the_plain_reverse_diffusion(tiny_api):
    predictor, plan = tiny_api.predictor, tiny_api.plan()
    depth = DepthPlacement(tiny_api.config)
    inputs = TileInputs(tiny_api.config, plan, predictor.device, depth)(plan.tiles[0])
    # The seed gives the first state, then the latent and the noise of each step.
    generator = make_generator(3)
    state = randn((1, 2, *plan.region_shape), generator)
    for transition in reversed(range(predictor.diffusion.timesteps)):
        latent = randn((1, LATENT_CHANNELS), generator)
        clean = predictor(state, transition, latent, **inputs)
        noise = randn(state.shape, generator) if transition else None
        state = predictor.diffusion.sample_posterior(state, clean, transition, noise)
    inside = (slice(plan.margin, -plan.margin),) * 3
    fractions = (state[0, :, *inside] + 1) / 2
    torch.testing.assert_close(tiny_api.generate_probs(seed=3), fractions)


def test_blocks_give_the_tiled_size(tiny_api):
    patch, overlap = tiny_api.lr_size, 4
    edge = patch + (2 - 1) * (patch - 2 * overlap)
    volume = tiny_api.generate(blocks=(2, 2, 2), overlap=overlap, seed=0)
    assert volume.shape == (edge,) * 3
    estimate = tiny_api.estimate_memory(blocks=(2, 2, 2), overlap=overlap)
    assert estimate.shape == (edge,) * 3
    with pytest.raises(ValueError, match="2 \\* overlap < patch"):
        tiny_api.generate(blocks=(2, 2, 2), overlap=patch // 2, seed=0)


def test_each_z_tile_gets_the_depth_of_its_rows(tiny_api, monkeypatch):
    calls = []

    class Recorded(TileInputs):
        def __call__(self, tile):
            result = super().__call__(tile)
            calls.append((tile, result))
            return result

    monkeypatch.setattr(src.api, "TileInputs", Recorded)
    origin, extent = 20.0, 200.0
    options = {"blocks": (2, 1, 1), "overlap": 4}
    tiny_api.generate(seed=0, depth_origin=origin, depth_extent=extent, **options)
    plan = tiny_api.plan(**options)
    spacing = tiny_api.pixels_per_voxel
    starts = sorted({tile.source[0].start for tile, _ in calls})
    assert len(starts) == 2
    for tile, result in calls:
        rows = torch.arange(tile.source[0].start, tile.source[0].stop) - plan.margin
        source = origin + (rows + 0.5) * spacing
        depths = (2 * source / extent - 1).clamp(-1, 1)
        torch.testing.assert_close(result["depth"], encode_depth(depths[None]))


def test_the_denoiser_reads_no_margin_rows_beyond_the_coating(tiny_api, monkeypatch):
    model, rows = tiny_api.predictor.model, []
    predict = model.predict_logits

    def recorded(noisy, *args, **inputs):
        rows.append(noisy.shape[2])
        return predict(noisy, *args, **inputs)

    monkeypatch.setattr(model, "predict_logits", recorded)
    patch, margin = tiny_api.lr_size, tiny_api.margin
    height = patch * tiny_api.pixels_per_voxel
    extent = 3 * height
    voxel = tiny_api.pixels_per_voxel
    # One voxel inside the surface, part of the margin still lies beyond it.
    for origin, margins in ((0.0, 1), (voxel, 1), (height, 2), (2 * height, 1)):
        rows.clear()
        tiny_api.generate(seed=0, depth_origin=origin, depth_extent=extent)
        assert set(rows) == {patch + margins * margin}


def test_depth_beyond_the_coating_is_held_at_its_face(tiny_api):
    # A volume deeper than the coating is allowed: its rows clamp to +1.
    extent = tiny_api.config.data.depth_extent
    depth = round(extent / tiny_api.pixels_per_voxel) + 8
    tiny_api.generate(shape=(depth, 16, 16), seed=0, overlap=4)
    tiny_api.generate(seed=0, depth_origin=extent - 1)


def test_fraction_targets_are_validated(tiny_api):
    with pytest.raises(ValueError, match="2 entries"):
        tiny_api.generate(seed=0, fractions=[1.0])
    with pytest.raises(ValueError, match="sum to 1"):
        tiny_api.generate(seed=0, fractions=[0.5, 0.6])
    with pytest.raises(ValueError, match="not both"):
        tiny_api.generate(
            seed=0, fractions=[0.5, 0.5], profile={"points": [[0, [0.5, 0.5]]]}
        )
    with pytest.raises(ValueError, match="increase"):
        tiny_api.generate(
            seed=0, profile={"points": [[0.5, [0.5, 0.5]], [0.2, [0.5, 0.5]]]}
        )


def test_profile_rows_interpolate_over_depth():
    profile = {"points": [[0.0, [1.0, 0.0]], [1.0, [0.0, 1.0]]]}
    target = FractionTarget(2, profile=profile)
    depths = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    expected = torch.tensor([[1.0, 0.5, 0.0, 0.0], [0.0, 0.5, 1.0, 1.0]])
    torch.testing.assert_close(target.rows(depths), expected)
    constant = FractionTarget(2, profile=profile | {"interpolation": "constant"})
    torch.testing.assert_close(constant.rows(depths)[0], torch.tensor([1.0, 1, 0, 0]))


def test_fraction_guidance_moves_the_volume(tiny_api):
    plain = tiny_api.generate_probs(shape=16, seed=0)
    pulled = tiny_api.generate_probs(shape=16, seed=0, fractions=[0.9, 0.1])
    assert pulled[0].mean() > plain[0].mean()


def test_an_output_smaller_than_the_patch_is_rejected(tiny_api):
    with pytest.raises(ValueError, match="at least the patch"):
        tiny_api.generate(shape=tiny_api.lr_size - 1, seed=0)


def test_blocks_and_shape_together_are_rejected(tiny_api):
    with pytest.raises(ValueError, match="only one of blocks and shape"):
        tiny_api.generate(blocks=(2, 2, 2), shape=(32, 32, 32), seed=0)


def test_generate_labels_and_fractions(tiny_lr_run):
    api = LowResolutionAPI(tiny_lr_run, device="cpu")
    volume = api.generate(shape=16, seed=0)
    assert volume.dtype == torch.uint8
    assert set(volume.unique().tolist()) <= {0, 1}
    probs = api.generate_probs(shape=16, seed=0)
    assert probs.shape == (2, 16, 16, 16)
    torch.testing.assert_close(probs.sum(0), torch.ones(16, 16, 16))
    with pytest.raises(ValueError, match="storage"):
        api.generate(storage="disk")
    with pytest.raises(ValueError, match="multiples of 2"):
        api.prepare_image(torch.zeros(15, 16, dtype=torch.long))
    assert api.prepare_image(torch.zeros(32, 24, dtype=torch.long)).shape == (2, 16, 12)


def test_sr_tiles_at_the_training_size(tiny_configs, random_export):
    lr, sr = tiny_configs["lr"], tiny_configs["sr"]
    api = SuperResolutionAPI(random_export(sr, "tiny_sr", lr=lr), "cpu")
    low = torch.randint(2, (24, 24, 24), dtype=torch.uint8)
    plan = api.plan(low.shape)
    assert plan.tile_count > 1
    assert api.refine(low, seed=0).shape == (48, 48, 48)
