import torch


class Diffusion:
    """The variance-preserving noise schedule (Xiao et al. 2022). State 0 is
    the clean image, state `timesteps` is noise, and transition t lies between
    states t and t + 1."""

    def __init__(self, timesteps, beta_min, beta_max):
        time = torch.linspace(0.0, 1.0, timesteps + 1, dtype=torch.float64)
        log_alpha_bars = -0.5 * (beta_max - beta_min) * time.square() - beta_min * time
        alpha_bars = log_alpha_bars.exp()
        log_step = log_alpha_bars.diff()
        alphas = torch.cat((alpha_bars[:1], log_step.exp()))
        betas = torch.cat((time[:1], -log_step.expm1()))
        variances = -log_alpha_bars.expm1()

        self.timesteps = timesteps
        # Differences and ratios come before rounding near-one values to fp32.
        self.alpha_bars = alpha_bars.float()
        self.alphas = alphas.float()
        self.betas = betas.float()
        self.noise_std = variances.sqrt().float()
        self.posterior_clean_coef = (
            betas[1:] * alpha_bars[:-1].sqrt() / variances[1:]
        ).float()
        self.posterior_current_coef = (
            alphas[1:].sqrt() * variances[:-1] / variances[1:]
        ).float()
        self.posterior_variance = (betas[1:] * variances[:-1] / variances[1:]).float()

    def add_noise(self, clean, state, noise):
        """x_state drawn from the clean image."""
        return self.alpha_bars[state].sqrt() * clean + self.noise_std[state] * noise

    def sample_pair(self, clean, transition, previous_noise, step_noise):
        """(x_t, x_t+1) drawn from the clean image."""
        state = transition + 1
        previous = self.add_noise(clean, transition, previous_noise)
        current = (
            self.alphas[state].sqrt() * previous + self.betas[state].sqrt() * step_noise
        )
        return previous, current

    def sample_posterior(self, current, prediction, transition, noise):
        """x_t drawn from x_t+1 and the predicted clean image, which is the
        result itself at transition 0."""
        if transition == 0:
            return prediction
        mean = (
            self.posterior_clean_coef[transition] * prediction
            + self.posterior_current_coef[transition] * current
        )
        return mean + self.posterior_variance[transition].sqrt() * noise
