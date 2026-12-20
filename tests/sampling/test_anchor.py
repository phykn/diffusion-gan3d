from dataclasses import replace

import pytest
import torch

from src.api import LowResolutionAPI, PlaneAnchor
from src.model.diffusion import Diffusion
from src.sampling.anchors import encode_anchors, place_anchors
from src.sampling.guidance import Guidance
from src.sampling.plan import make_plan

SHAPE = (6, 8, 10)


def reference_anchors():
    image = torch.zeros((4, 4), dtype=torch.long)
    return [
        PlaneAnchor(image, plane="xy", at=2, position=(2, 2)),
        PlaneAnchor(image, plane="xz", at=3, position=(0, 2)),
    ]


def guidance(anchors, plan):
    return Guidance(plan, 3, 1.0, None, Diffusion(2, 0.1, 20.0), anchors=anchors)


def test_conflicting_intersections_are_rejected():
    anchors = reference_anchors()
    anchors[1] = replace(anchors[1], image=torch.ones_like(anchors[1].image))
    with pytest.raises(ValueError, match="conflicting intersections"):
        encode_anchors(place_anchors(anchors, SHAPE, 3), SHAPE, check=True)
    # The tiles check the same intersection before sampling.
    with pytest.raises(ValueError, match="conflicting intersections"):
        guidance(anchors, make_plan(SHAPE, 4, margin=2, overlap=1))


def test_each_tile_gets_its_part_of_the_anchors():
    anchors = reference_anchors()
    plan = make_plan(SHAPE, 4, margin=2, overlap=1)
    assert plan.tile_count > 1
    whole_image, whole_mask = encode_anchors(
        place_anchors(anchors, plan.output_shape, 3, plan.margin), plan.region_shape
    )
    tiles = guidance(anchors, plan)
    for index, tile in enumerate(plan.tiles):
        region = (slice(None), slice(None), *tile.source)
        guide = tiles(index, tile, 0)
        if guide is None:
            assert not whole_mask[region].any()
            continue
        assert torch.equal(guide.mask, whole_mask[region])
        torch.testing.assert_close(guide.image, whole_image[region])


LABELS = torch.zeros(4, 4, dtype=torch.long)


@pytest.mark.parametrize(
    ("anchor", "error", "match"),
    [
        ("not an anchor", TypeError, "PlaneAnchor"),
        (PlaneAnchor(LABELS, plane="zx"), ValueError, "anchor.plane"),
        (PlaneAnchor(LABELS, at=True), ValueError, "outside the volume"),
        (PlaneAnchor(LABELS, at=6), ValueError, "z runs 0..5"),
        (PlaneAnchor(LABELS, position=(5, 0)), ValueError, "outside the plane"),
        (
            PlaneAnchor(torch.zeros(9, 4, dtype=torch.long)),
            ValueError,
            "9x4 voxels but the xy plane of this volume is 8x10",
        ),
        (PlaneAnchor(torch.full((3, 4, 4), 0.5)), ValueError, "sum to one"),
    ],
)
def test_invalid_anchors_are_rejected(anchor, error, match):
    with pytest.raises(error, match=match):
        place_anchors([anchor], SHAPE, 3)


@pytest.fixture(scope="module")
def tiny_api(tiny_configs, random_export):
    return LowResolutionAPI(random_export(tiny_configs["lr"], "tiny_lr"), "cpu")


def test_zero_guidance_matches_no_anchor(tiny_api):
    labels = torch.randint(tiny_api.num_phases, (16, 16), generator=torch.Generator())
    anchor = PlaneAnchor(labels, plane="xy", at=5)
    plain = tiny_api.generate(shape=24, seed=1)
    anchored = tiny_api.generate([anchor], shape=24, seed=1, guidance=0.0)
    assert tiny_api.estimate_memory(shape=24, anchors=[anchor], guidance=0) == (
        tiny_api.estimate_memory(shape=24)
    )
    assert torch.equal(plain, anchored)
    guided = tiny_api.generate([anchor], shape=24, seed=1, guidance=1.0)
    assert not torch.equal(plain, guided)
