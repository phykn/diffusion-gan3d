import torch

from src.data.augment import flip_sections, flip_volumes


def _flips(original, flipped):
    """Which of (identity, x flip, y flip, both) each sample got."""
    candidates = (
        original,
        original.flip(-1),
        original.flip(-2),
        original.flip(-1).flip(-2),
    )
    return [
        next(i for i, c in enumerate(candidates) if torch.equal(c[n], flipped[n]))
        for n in range(len(original))
    ]


def test_side_sections_never_flip_z():
    sections = torch.rand(64, 2, 5, 7)
    generator = torch.Generator().manual_seed(0)
    (flipped,) = flip_sections((sections,), 1, generator)
    assert set(_flips(sections, flipped)) == {0, 1}


def test_xy_sections_and_volumes_flip_both_axes():
    sections = torch.rand(64, 2, 5, 7)
    (flipped,) = flip_sections((sections,), 0, torch.Generator().manual_seed(0))
    assert set(_flips(sections, flipped)) == {0, 1, 2, 3}
    volumes = torch.rand(16, 2, 3, 4, 5)
    flipped = flip_volumes(volumes, torch.Generator().manual_seed(0))
    for volume, result in zip(volumes, flipped, strict=True):
        # z (dim 1 here) is never reversed.
        assert any(
            torch.equal(volume.flip(dims), result)
            if dims
            else torch.equal(volume, result)
            for dims in ((), (-1,), (-2,), (-1, -2))
        )


def test_pairs_share_one_flip():
    previous = torch.rand(32, 2, 4, 4)
    current = torch.rand(32, 2, 4, 4)
    a, b = flip_sections((previous, current), 0, torch.Generator().manual_seed(1))
    assert _flips(previous, a) == _flips(current, b)
