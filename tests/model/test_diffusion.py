import pytest
import torch

from src.model.diffusion import Diffusion

DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def test_vp_schedule_is_monotonic():
    process = Diffusion(11, beta_min=0.1, beta_max=20.0)
    normalized_time = torch.linspace(0.0, 1.0, 12)
    expected = torch.exp(
        -0.5 * (20.0 - 0.1) * normalized_time.square() - 0.1 * normalized_time
    )

    assert torch.allclose(process.alpha_bars, expected)
    assert process.alpha_bars[0].item() == 1.0
    assert bool(torch.all(process.alpha_bars[1:] < process.alpha_bars[:-1]))
    assert process.betas[0].item() == 0.0
    assert bool(torch.all((process.betas[1:] > 0) & (process.betas[1:] < 1)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_schedule_preserves_noise_and_posterior(dtype):
    process = Diffusion(4, beta_min=0.0, beta_max=1e-8)
    clean = torch.zeros(1, 1, dtype=dtype)
    noisy = process.add_noise(clean, 2, torch.ones_like(clean))
    expected = (-torch.expm1(torch.tensor(-1.25e-9, dtype=torch.float64))).sqrt()
    assert noisy.dtype == dtype
    assert torch.allclose(noisy.float(), expected.float().reshape(1, 1), rtol=0.01)

    current = torch.ones_like(clean)
    sample = process.sample_posterior(current, current, 1, torch.zeros_like(current))
    assert torch.allclose(sample.float(), torch.ones(1, 1), rtol=0.01)


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_schedule_preserves_markov_step_noise(dtype):
    process = Diffusion(4, beta_min=0.0, beta_max=1e-8)
    clean = torch.zeros(1, 1, dtype=dtype)
    previous, current = process.sample_pair(
        clean, 0, torch.zeros_like(clean), torch.ones_like(clean)
    )
    expected = (-torch.expm1(torch.tensor(-3.125e-10, dtype=torch.float64))).sqrt()

    assert torch.equal(previous, clean)
    assert current.dtype == dtype
    assert torch.allclose(current.float(), expected.float().reshape(1, 1), rtol=0.01)


@pytest.mark.parametrize("transition", [0, 4])
def test_sample_pair_uses_correlated_markov_transition(transition):
    process = Diffusion(6, 0.1, 20.0)
    clean = torch.linspace(-1.0, 1.0, 2 * 2 * 3 * 3).reshape(2, 2, 3, 3)
    previous_noise = torch.linspace(1.0, -1.0, clean.numel()).reshape_as(clean)
    step_noise = torch.full_like(clean, 0.25)

    previous, current = process.sample_pair(
        clean, transition, previous_noise, step_noise
    )

    alpha_bar = process.alpha_bars[transition]
    want_prev = alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * previous_noise
    alpha, beta = process.alphas[transition + 1], process.betas[transition + 1]
    want_curr = alpha.sqrt() * want_prev + beta.sqrt() * step_noise
    assert torch.allclose(previous, want_prev)
    assert torch.allclose(current, want_curr)


def test_transition_zero_returns_the_prediction():
    process = Diffusion(4, 0.1, 20.0)
    current, prediction = torch.randn(2, 3, 1, 4, 4)
    noise = torch.full_like(current, 1_000.0)
    assert process.sample_posterior(current, prediction, 0, noise) is prediction


@pytest.mark.parametrize("transition", range(1, 6))
def test_posterior_keeps_the_marginal_of_the_previous_state(transition):
    # Drawing x_t from x_t+1 must give x_t's own mean and variance around x_0.
    process = Diffusion(6, 0.1, 20.0)
    one, zero = torch.ones(1, 1), torch.zeros(1, 1)
    mean = process.sample_posterior(
        process.add_noise(one, transition + 1, zero), one, transition, zero
    )
    torch.testing.assert_close(mean, process.add_noise(one, transition, zero))
    from_current = process.sample_posterior(
        process.add_noise(zero, transition + 1, one), zero, transition, zero
    )
    from_noise = process.sample_posterior(zero, zero, transition, one)
    std = (from_current.square() + from_noise.square()).sqrt()
    torch.testing.assert_close(std, process.add_noise(zero, transition, one))
