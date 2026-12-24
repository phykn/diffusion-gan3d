"""The numbers printed in paper/README.md are those of paper/assets/*.json."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "paper/assets"
PAPER = (ROOT / "paper/README.md").read_text(encoding="utf-8")
SIMULATED = ("anode", "particles")
AXES = "zyx"
PHASES = {
    "anode": ("Pore", "Graphite", "Silicon"),
    "particles": ("Pore", "Small spheres", "Long ellipsoids"),
}


def read(name):
    return json.loads((ASSETS / f"{name}.json").read_text(encoding="utf-8"))


def table(header):
    """Cells of the paper table whose first column is header, by row name."""
    lines = PAPER.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {header} |"))
    rows = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        name, *cells = (cell.strip() for cell in line.strip("|").split("|"))
        rows[name] = cells
    return rows


def spread(values, digits, scale=1):
    """Mean ± standard deviation of a summary or of raw values."""
    if not isinstance(values, dict):
        values = {"mean": np.mean(values), "std": np.std(values, ddof=1)}
    return f"{scale * values['mean']:.{digits}f} ± {scale * values['std']:.{digits}f}"


def signed(value, digits=1):
    return f"{value:+.{digits}f}".replace("-", "−")


def bruggeman_error(heldout, axis):
    estimate = np.mean(heldout["fraction_0"]) ** -0.5
    return 100 * (estimate / np.mean(heldout[f"tortuosity_{axis}"]) - 1)


def tortuosity_rows():
    rows = {}
    for name in SIMULATED:
        results, held = read(f"{name}-results"), read(f"{name}-heldout")
        for axis in AXES:
            error = held["tortuosity_error"][axis]
            reach = stats.t.ppf(0.975, 3) * error["sr"]["error_sem"]
            mean = error["sr"]["error_percent"]
            rows[f"{name.capitalize()}, {axis}"] = [
                spread(results["sr"]["tortuosity_phase0"][axis]["generated"], 3),
                spread(held["heldout"][f"tortuosity_{axis}"], 3),
                f"{signed(mean)}% [{signed(mean - reach)}, {signed(mean + reach)}]",
                f"{signed(error['nearest']['error_percent'])}%",
                f"{signed(bruggeman_error(held['heldout'], axis))}%",
            ]
    return rows


def chord_rows():
    rows = {}
    for name in SIMULATED:
        generated = read(f"{name}-results")["sr"]["chord_mean"]
        held = read(f"{name}-heldout")["heldout"]
        for phase, label in enumerate(PHASES[name]):
            rows[f"{name.capitalize()}, {label.lower()}"] = [
                f"{generated[str(phase)][axis]['generated']['mean']:.1f} / "
                f"{np.mean(held[f'chord_{phase}_{axis}']):.1f}"
                for axis in AXES
            ]
    return rows


def copy_rows():
    rows = {}
    for name in SIMULATED:
        match = read(f"{name}-heldout")["closest_training_match"]
        for plane in ("xy", "xz", "yz"):
            rows[f"{name.capitalize()}, {plane}"] = [
                f"{spread(match[source][plane], 1, 100)}%"
                for source in ("generated", "heldout")
            ]
    return rows


def micrograph_rows():
    results = read("sr-results")
    real = results["real"]

    def cells(summary):
        errors = [
            np.mean([plane[key] for plane in summary["planes"].values()])
            for key in ("two_point_mae", "chord_tv", "cluster_error")
        ]
        return [
            f"{summary['structure']:.2f}",
            *(f"{error:.3f}" for error in errors),
            spread(summary["phase0_fraction"], 3),
            spread(summary["interface_density"], 4),
        ]

    return {
        "Real crops": [
            *["–"] * 4,
            spread(real["phase0_fraction"], 3),
            spread(real["interface_density"], 4),
        ],
        "LR, nearest": cells(results["baselines"]["nearest"]),
        "LR, trilinear": cells(results["baselines"]["linear"]),
        "SR": cells(results["sr"]),
    }


@pytest.mark.parametrize(
    ("header", "rows"),
    [
        ("Material, axis", tortuosity_rows),
        ("Material, phase", chord_rows),
        ("Material, plane", copy_rows),
        ("Volumes", micrograph_rows),
    ],
)
def test_tables_match_the_results(header, rows):
    assert table(header) == rows()


def test_statements_about_heldout_volumes():
    errors, bruggeman = [], []
    for name in SIMULATED:
        results, held = read(f"{name}-results")["sr"], read(f"{name}-heldout")
        for axis in AXES:
            error = held["tortuosity_error"][axis]["sr"]
            reach = stats.t.ppf(0.975, 3) * error["error_sem"]
            errors.append(error["error_percent"])
            bruggeman.append(bruggeman_error(held["heldout"], axis))
            assert abs(error["error_percent"]) + reach < 5
            # "for the particles all three intervals exclude zero"
            assert name == "anode" or error["error_percent"] > reach

        def ratio(tau):
            return f"{tau['z'] / ((tau['y'] + tau['x']) / 2):.2f}"

        generated = results["tortuosity_phase0"]
        pair = (
            ratio({axis: generated[axis]["generated"]["mean"] for axis in AXES}),
            ratio(
                {axis: np.mean(held["heldout"][f"tortuosity_{axis}"]) for axis in AXES}
            ),
        )
        assert "{} in the generated anode against {}".format(*pair) in PAPER or (
            "{} against {} in the particles".format(*pair) in PAPER
        )
        chords = max(
            abs(
                results["chord_mean"][str(phase)][axis]["generated"]["mean"]
                / np.mean(held["heldout"][f"chord_{phase}_{axis}"])
                - 1
            )
            for phase in range(3)
            for axis in AXES
        )
        assert f"{100 * chords:.1f}% for the {name}" in PAPER
        assert all(
            abs(
                results["phase_fractions"][str(phase)]["generated"]["mean"]
                - np.mean(held["heldout"][f"fraction_{phase}"])
            )
            < 0.005
            for phase in range(3)
        )
        match = held["closest_training_match"]
        for plane in ("xy", "xz", "yz"):
            gap = match["generated"][plane]["mean"] - match["heldout"][plane]["mean"]
            assert gap < 0.001
    assert min(errors) > 0
    assert PAPER.count(f"within {max(errors):.1f}%") == 3
    assert f"at most {max(errors):.1f}%" in PAPER
    assert f"up to {max(map(abs, bruggeman)):.0f}%" in PAPER
    assert f"off by {signed(min(bruggeman), 0)}% to {signed(max(bruggeman), 0)}%" in (
        PAPER
    )


def test_statements_about_structure():
    anode, particles = (read(f"{name}-results") for name in SIMULATED)
    bands = anode["sr"]["profile"]["bands"]
    generated, real = bands["generated"][2], bands["real"][2]
    assert (
        f"silicon rises from {generated[0]:.3f} to {generated[-1]:.3f}, "
        f"against {real[0]:.3f} to {real[-1]:.3f}"
    ) in PAPER

    def score(volumes):
        return f"{volumes['sections']['structure']:.2f}"

    (an, a, al), (pn, p, pl) = (
        (
            score(results["baselines"]["nearest"]),
            score(results["sr"]),
            score(results["baselines"]["linear"]),
        )
        for results in (anode, particles)
    )
    assert f"from {an} to {a} for the anode and from {pn} to {p}" in PAPER
    assert f"(trilinear enlargement: {al} and {pl})" in PAPER

    last = [
        value
        for phase in (1, 2)
        for value in (
            anode["sr"]["profile"]["generated"][phase][-1],
            anode["sr"]["profile"]["real"][phase][-1],
        )
    ]
    assert (
        "graphite takes {:.2f} of the section against {:.2f} in the training "
        "volumes, and silicon {:.2f} against {:.2f}"
    ).format(*last) in PAPER

    ratios = []
    for name, results, phase, text in (
        (
            "anode",
            anode,
            "1",
            "{} of the graphite after SR, against {} in the held-out volumes and {} in",
        ),
        ("particles", particles, "2", "the shares are {}, {} and {}."),
    ):
        held = read(f"{name}-heldout")["heldout"][f"largest_component_{phase}"]
        refined, enlarged = (
            volumes["largest_component"][phase]["generated"]
            for volumes in (results["sr"], results["baselines"]["nearest"])
        )
        ratios.append(refined["mean"] / np.mean(held))
        shares = (f"{spread(v, 0, 100)}%" for v in (refined, held, enlarged))
        assert text.format(*shares) in PAPER
        # "the 95% confidence intervals of both differences still include zero"
        error = np.sqrt(refined["std"] ** 2 / 4 + np.var(held, ddof=1) / 4)
        excess = refined["mean"] - np.mean(held)
        assert 0 < excess < stats.t.ppf(0.975, 3) * error
        # "more than half" of the excess, all of it for graphite, arises in SR.
        assert refined["mean"] - enlarged["mean"] > excess / 2
    assert enlarged["mean"] > np.mean(held)
    assert f"up to {max(ratios):.1f} times too large" in PAPER

    # Appendix B: the LR grid.
    gaps = [
        100 * (1 - axis["generated"]["mean"] / axis["real"]["mean"])
        for results in (anode, particles)
        for axis in results["lr"]["tortuosity_phase0"].values()
    ]
    assert f"{min(gaps):.1f}–{max(gaps):.1f}% lower" in PAPER
    lr = [read("lr-results")["training_minutes"]]
    sr = [read("sr-results")["training_minutes"]]
    lr += [results["lr_training_minutes"] for results in (anode, particles)]
    assert (
        f"LR took {min(lr):.0f}–{max(lr):.0f} minutes and SR "
        f"{particles['training_minutes']:.0f}–{max(sr):.0f} minutes"
    ) in PAPER


def test_statements_about_the_micrograph():
    results = read("sr-results")
    last = results["sr"]
    tau = {axis: last["tortuosity_phase0"][axis]["mean"] for axis in AXES}
    values = (spread(last["tortuosity_phase0"][axis], 2) for axis in AXES)
    assert "{}, {} and {} along z, y and x".format(*values) in PAPER
    assert f"z value is {100 * (tau['z'] / tau['x'] - 1):.0f}% above" in PAPER
    assert (
        f"pore fraction is {last['phase0_fraction']['mean']:.3f} against "
        f"{results['real']['phase0_fraction']['mean']:.3f}"
    ) in PAPER
    assert (
        f"is {last['interface_density']['mean']:.4f} against "
        f"{results['real']['interface_density']['mean']:.4f}"
    ) in PAPER
    nearest, linear = (
        results["baselines"][name]["structure"] for name in ("nearest", "linear")
    )
    assert (
        f"section score is {last['structure']:.2f}, against {nearest:.2f} and "
        f"{linear:.2f}"
    ) in PAPER


def test_statements_about_plane_conditioning():
    anchor = read("lr-results")["anchor"]
    external, internal = anchor["external"], anchor["internal"]

    def mean(rows, key):
        return np.mean([row[key] for row in rows])

    exact, baseline = (100 * mean(external, k) for k in ("exact", "exact_baseline"))
    assert f"with {exact:.0f}% voxel agreement" in PAPER
    assert (
        f"matched in {exact:.1f}% of its voxels, against {baseline:.1f}% for" in PAPER
    )
    assert f"volume is matched in {100 * mean(internal, 'exact'):.1f}%" in PAPER
    near, four, twelve = (
        100 * np.mean([row["reference"][str(d)]["anchored"] for row in internal])
        for d in (1, 4, 12)
    )
    assert (
        f"{near:.1f}% one voxel from the plane, {four:.1f}% at four voxels and "
        f"{twelve:.1f}% at twelve"
    ) in PAPER
    free = 100 * np.mean([row["reference"]["12"]["baseline"] for row in internal])
    assert f"above the {free:.1f}% found there without" in PAPER
    eight = [row for row in anchor["coverage"] if row["count"] == 8]
    assert f"agree in {100 * mean(eight, 'free_planes'):.1f}% of voxels" in PAPER
    assert f"changes {mean(external, 'first_change_ratio'):.2f} times as fast" in PAPER
    assert (
        f"against {mean(external, 'first_change_ratio_baseline'):.2f} without" in PAPER
    )
    assert f"the value is {mean(internal, 'first_change_ratio'):.2f}." in PAPER


def test_figures_and_citations_exist():
    figures = re.findall(r'<img src="([^"]+)"', PAPER)
    assert figures
    assert all((ROOT / "paper" / figure).is_file() for figure in figures)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    figures = re.findall(r'<img src="([^"]+)"', readme)
    assert "paper/assets/sr-volume.png" in figures
    assert all((ROOT / figure).is_file() for figure in figures)

    body, references = PAPER.split("## References")
    listed = [int(n) for n in re.findall(r"^\[(\d+)\]", references, re.M)]
    cited = {
        int(n)
        for group in re.findall(r"\[(\d+(?:, \d+)*)\](?!\()", body)
        for n in group.split(", ")
    }
    assert listed == list(range(1, len(listed) + 1))
    assert cited == set(listed)


def test_math_uses_only_what_github_renders():
    # GitHub refuses operatorname, and Markdown turns an escaped comma into a plain one.
    assert "\\operatorname" not in PAPER
    assert "\\," not in PAPER
