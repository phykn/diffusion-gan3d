<div align="center">
  <h1>Pore tortuosity along each axis from 2D sections alone:<br>two-stage diffusion-GAN generation of 3D microstructures</h1>
</div>

## Abstract

Transport models of porous electrodes need a three-dimensional microstructure, but most laboratories measure two-dimensional sections. Methods that generate 3D volumes from 2D images are usually judged by section statistics, which do not determine transport in 3D. We test directly whether a generator trained only on 2D label sections reproduces the pore tortuosity factor along each axis. The generator has two stages: a low-resolution denoising diffusion GAN places the phases, and a second one refines them to the source resolution; both see real data only through 2D critics. On two simulated three-phase materials with opposite anisotropy, a graded graphite–silicon anode and a packing of long particles, we compare generated 256³ volumes with four volumes per material that supplied no training section. The training data are all sections of two or four other volumes. The mean tortuosity factor agrees within 2.1% along every axis, and every 95% confidence interval lies within ±5%. The Bruggeman relation, which uses only the porosity, misses by up to 34%. Generated sections are no closer to the training sections than those of the independent volumes are, so the agreement does not come from copying. Contacts between solid particles are less reliable: super-resolution tends to join them, and the largest connected body of a solid phase is on average up to 2.6 times too large. We also apply the method to one segmented micrograph, where no 3D truth exists, and show that a measured plane can be imposed at inference, without retraining, with 95% voxel agreement. All results come from one training run per stage and material.

## 1. Introduction

The effective diffusivity of a porous electrode depends on how its pores connect in three dimensions, and limits how fast a battery can be charged [2]. Particle shape and alignment make this resistance directional: in electrodes of flake graphite, the through-plane tortuosity can be several times the in-plane one [1]. Tomography measures the 3D structure, but it is slower, costlier and often less resolved than a polished section under an electron microscope. Generating a representative 3D volume from sections would bring image-based transport modelling to laboratories that have only the sections.

The problem is under-determined. Classical reconstruction matches statistical descriptors of 2D cuts [3], and different 3D structures can share the same descriptors [4, 5]. Learned generators replace chosen descriptors by a trained judge. Transfer learning and adversarial networks reconstruct volumes from single images [6, 7]; SliceGAN trains a 3D generator against 2D discriminators on its sections [8]; diffusion models have since been applied to microstructures in 2D [9] and extended to 3D from 2D training data [10, 11]. These methods can produce convincing sections. What a user of the volume needs, however, is a 3D property, and correct sections do not guarantee it: a sheared structure can look right in two of three planes, and a small bias in pore necks changes the resistance while barely changing the image.

We therefore make transport the test. Our contributions are:

1. **A two-stage 2D-to-3D generator** in which every real example is a 2D section. It handles any number of phases, sections that differ between planes, and gradients along the coating depth (Section 2).
2. **A test against 3D truth that the training never saw.** Two simulated materials with opposite anisotropy give known 3D volumes. Tortuosity is compared per axis with held-out volumes, with confidence intervals, and set against a porosity-only estimate and a check for copying (Sections 3.1–3.3).
3. **An account of where the volumes are wrong**: connectivity of the solid phases, the rows next to a coating surface, and fine debris in a real micrograph (Sections 3.4–3.5).
4. **Conditioning on a measured plane at inference**, without a condition in training (Section 3.6).

<p align="center"><img src="assets/overview.png" alt="Three orthogonal label sections, a generated low-resolution volume and its super-resolved version" width="900"></p>
<p align="center"><em>Figure 1. The method on the simulated anode. Left: the training data are label sections normal to each axis (black: pore, gray: graphite, white: silicon). Center: a generated low-resolution volume. Right: the same volume refined to the source resolution. The volumes are cut open and drawn with depth z upward, so the silicon-rich bottom of the coating is on top.</em></p>

## 2. Method

### 2.1 Overview

A volume is an array over depth z and the in-plane axes y and x, with one label per voxel. Training data are label images of sections normal to z (xy), y (xz) and x (yz). They need not come from the same place or meet each other. A plane without images of its own can borrow those of another plane if the material is taken to be isotropic between them.

Stage 1 (LR) generates volumes at half the source resolution, which lets a 64³ block cover 128 source pixels and so several particles. Stage 2 (SR) doubles the resolution. Both are 3D denoisers trained against 2D critics. The LR stage is trained first and then frozen.

### 2.2 Denoising diffusion GAN

Phases are one-hot vectors scaled to ±1 and noised by a variance-preserving diffusion with ten transitions. Following denoising diffusion GANs [12], the generator $G$, a 3D U-Net, takes the noisy volume $x_{t+1}$, the step $t$ and a random latent $z$, and predicts the phase probabilities $p$ of the clean volume. With $\hat x_0=2p-1$, the Gaussian posterior $q(x_t\mid x_{t+1},\hat x_0)$ [13] gives the next state. A few large steps suffice because the adversarial loss, not a squared error, shapes each transition.

The critics are 2D. For each plane, sections are cut from the generated pair $(x_t,x_{t+1})$ and compared with real sections noised in the same way. One critic $D$ per plane, which also receives the step $t$, scores such a pair at every scale of an area pyramid down to 16² pixels, and the losses are averaged over the scales. Training uses the regularized relativistic loss of R3GAN [14, 15],

$$
\mathcal L_D=\mathbb E\big[\operatorname{softplus}\big(D(\tilde x)-D(x)\big)\big]+\frac{\gamma}{2}\,\mathbb E\big[\lVert\nabla_{x_t}D(x)\rVert^2+\lVert\nabla_{x_t}D(\tilde x)\rVert^2\big],
$$

where $x$ is a real and $\tilde x$ a generated pair, and the generator minimizes the same relativistic term with the roles exchanged. Both penalties are applied at every critic update.

### 2.3 Depth

Coatings are not uniform from surface to current collector. The generator receives the depth of every voxel, as sines and cosines of its position in the coating. Each training volume takes its depth range from a real side section, so generated and real side sections cover the same depths. The critics of the xz and yz planes receive the depth of each image row by projection, that is, as an inner product with their last features [16]. This lets the critic judge whether a structure fits its depth. Sections are flipped only along x and y, never along z, and are not rotated.

### 2.4 Losses on the volume

Two terms complement the critics, which see one section at a time.

*Mirror balance.* A structure $f(y,x-z)$ keeps xy and yz sections realistic but shears every xz section. For each coordinate plane we tabulate the phase pairs $P$ found at a diagonal offset $(a,b)$ and at its mirror image $(a,-b)$, and penalize their difference beyond a tolerance $\epsilon=0.02$:

$$
\mathcal L_{\text{mirror}}=\mathbb E\big[\max\big(0,\tfrac12\lVert P_{a,b}-P_{a,-b}\rVert_1-\epsilon\big)\big].
$$

The mirrored axis is always in-plane, so a depth gradient is not penalized. The term assumes a material without a preferred tilt direction.

*Real transitions.* At the last denoising step, the joint phase frequencies at gaps of 1–8 voxels in side sections are matched to those of real sections at the same depths.

### 2.5 Super-resolution

The SR denoiser has the same form and also receives the LR phase fractions. During training it refines a bank of eight volumes from the frozen LR generator, one of which is replaced every ten steps. Its critics compare its sections with real ones at source resolution. A consistency loss keeps the area-downsampled output close to the LR input. Half of the training inputs are noised at a random strength, which is given to the network, so that it can tolerate errors of the first stage; this is the conditioning augmentation of cascaded diffusion [17].

### 2.6 Generation

Volumes larger than a training block are generated as overlapping tiles whose predictions are blended at every step [18]. Every tile knows its depth, so a coating of full thickness is assembled with its gradient.

A measured section can be imposed when a volume is generated. The training has no such condition. Diffusion posterior sampling [19] moves each state along the gradient of the error between the predicted and the measured plane, and, as in RePaint [20], every step but the last is repeated five times with the known voxels replaced by their noised values, so the surroundings can adapt. The last step is free, so the imposed plane is matched closely but not exactly. Target phase fractions can be imposed by the same gradient; no experiment here uses them.

## 3. Results

### 3.1 Tortuosity along each axis against held-out volumes

The two simulated materials are three-phase packings of 256³ voxels with nearly the same porosity but opposite anisotropy. The *anode* holds flat graphite flakes lying in-plane, with silicon spheres that become frequent toward the bottom; its pores are most tortuous along z. The *particles* material holds ellipsoids elongated along z among small spheres; its pores are least tortuous along z. The models were trained on every section, along all three axes, of two anode volumes and four particle volumes. This is far more data than a laboratory usually has, so the test measures what sections can convey, not how few suffice. We then simulated four more volumes of each material with another random seed. No section of these was used in training.

Generated volumes reproduce the directional resistance of the held-out ones (Table 1, Figure 2). The error of the mean is at most 2.1%, and all six 95% confidence intervals lie within ±5%. The ratio of through-plane to mean in-plane tortuosity is 1.67 in the generated anode against 1.66 in the held-out one, and 0.78 against 0.79 in the particles. The Bruggeman relation, $\tau=\varepsilon^{-1/2}$ for porosity $\varepsilon$, gives nearly the same value for both materials and all axes, and is off by −34% to +15%. The right porosity is therefore not enough; the direction of the particles must be right too.

The errors are small but not all zero. All six means lie above the held-out ones, and for the particles all three intervals exclude zero.

| Material, axis | Generated | Held-out | Error, SR [95% CI] | LR error | Bruggeman |
|---|---:|---:|---:|---:|---:|
| Anode, z | 2.082 ± 0.010 | 2.061 ± 0.031 | +1.0% [−1.5, +3.5] | +0.5% | −34.3% |
| Anode, y | 1.249 ± 0.005 | 1.239 ± 0.008 | +0.8% [−0.4, +2.0] | +1.4% | +9.3% |
| Anode, x | 1.240 ± 0.007 | 1.239 ± 0.007 | +0.1% [−1.1, +1.4] | +1.8% | +9.4% |
| Particles, z | 1.188 ± 0.003 | 1.179 ± 0.002 | +0.7% [+0.2, +1.3] | +1.3% | +14.9% |
| Particles, y | 1.522 ± 0.007 | 1.502 ± 0.004 | +1.3% [+0.4, +2.2] | +2.2% | −9.8% |
| Particles, x | 1.533 ± 0.002 | 1.502 ± 0.006 | +2.1% [+1.4, +2.7] | +2.8% | −9.7% |

<p align="center"><em>Table 1. Pore tortuosity factor of 256³ volumes: mean ± standard deviation over four generated and four held-out volumes. Error: difference of the means, with its 95% confidence interval. LR error: the generated LR volumes enlarged by nearest-neighbor upsampling, without the SR stage. Bruggeman: error of the porosity-only estimate.</em></p>

<p align="center"><img src="assets/tortuosity.png" alt="Pore tortuosity factor per axis for held-out, training and generated volumes of both materials, and the error against held-out volumes" width="900"></p>
<p align="center"><em>Figure 2. (a, b) Pore tortuosity factor along each axis. Open circles: single real volumes; filled: mean ± standard deviation of four generated volumes; dashed: Bruggeman estimate. (c) Error of the generated mean against the held-out mean; bars: 95% confidence interval; shaded: ±5%.</em></p>

### 3.2 The structure behind the agreement

The sections show the features that set the transport: flat flakes and graded silicon in the anode, upright ellipsoids among spheres in the particles (Figures 3 and 4). Phase fractions agree with the held-out volumes within 0.005 in absolute value. Mean chord lengths, the run lengths of a phase along an axis, agree with the held-out volumes within 6.4% for the anode and 2.4% for the particles (Table 2).

The anode also follows the depth profile of the training volumes, although no profile is given at generation (Figure 5): over eight depth bands, silicon rises from 0.002 to 0.170, against 0.000 to 0.180 in the training volumes. The last rows are an exception. In the bottom row, graphite takes 0.35 of the section against 0.25 in the training volumes, and silicon 0.14 against 0.21.

| Material, phase | z | y | x |
|---|---:|---:|---:|
| Anode, pore | 12.1 / 12.5 | 24.5 / 26.2 | 25.1 / 26.3 |
| Anode, graphite | 10.1 / 10.3 | 23.5 / 24.9 | 24.0 / 24.9 |
| Anode, silicon | 12.3 / 12.3 | 12.3 / 12.8 | 12.7 / 12.8 |
| Particles, pore | 31.4 / 31.9 | 18.8 / 18.8 | 18.7 / 18.9 |
| Particles, small spheres | 13.0 / 13.1 | 13.2 / 13.0 | 13.0 / 13.0 |
| Particles, long ellipsoids | 43.9 / 44.6 | 16.9 / 17.4 | 17.1 / 17.3 |

<p align="center"><em>Table 2. Mean chord length in source pixels, generated / held-out, four volumes each.</em></p>

<p align="center"><img src="assets/anode-sections.png" alt="Sections of a real, a generated low-resolution and a super-resolved anode volume" width="900"></p>
<p align="center"><em>Figure 3. Anode. Sections of a training volume, a generated LR volume and its SR refinement. Black: pore; gray: graphite; white: silicon.</em></p>

<p align="center"><img src="assets/particles-sections.png" alt="Sections of a real, a generated low-resolution and a super-resolved particles volume" width="900"></p>
<p align="center"><img src="assets/particles-volume.png" alt="A real and a generated particles volume, cut open" width="720"></p>
<p align="center"><em>Figure 4. Particles. Top: as Figure 3; gray: small spheres; white: long ellipsoids. Bottom: a training volume and a generated one, cut open.</em></p>

<p align="center"><img src="assets/anode-profile.png" alt="Phase fraction of the anode along depth for real, LR and SR volumes" width="900"></p>
<p align="center"><em>Figure 5. Anode phase fractions along depth. Real: mean of the two training volumes. Shading: ±1 standard deviation over generated volumes.</em></p>

### 3.3 The volumes are not copies

A generator trained on few volumes could match them by reproducing their sections. For patches of 128² pixels we searched all training sections of the same plane, over all shifts and the flips used in training, for the best voxel agreement, and did the same with patches of the held-out volumes, which cannot be copies. Generated patches reach 60–68% on average, depending on material and plane, and held-out patches 60–69% (Table 3). In no plane do generated patches lie closer to the training data by more than 0.1 percentage points.

| Material, plane | Generated | Held-out |
|---|---:|---:|
| Anode, xy | 68.5 ± 3.2% | 68.9 ± 3.2% |
| Anode, xz | 60.5 ± 1.1% | 60.5 ± 1.6% |
| Anode, yz | 60.4 ± 1.2% | 60.7 ± 1.6% |
| Particles, xy | 60.1 ± 1.7% | 60.1 ± 1.4% |
| Particles, xz | 66.6 ± 2.7% | 68.3 ± 2.8% |
| Particles, yz | 66.2 ± 1.8% | 67.9 ± 2.4% |

<p align="center"><em>Table 3. Agreement of a 128² patch with its best match among all training sections; mean ± standard deviation over 32 patches per plane.</em></p>

### 3.4 What each stage contributes, and what remains wrong

**Super-resolution mainly corrects the sections.** Simple nearest-neighbor enlargement of the LR volumes already gives tortuosity within 2.8% (Table 1), so the transport is largely decided in the first stage. SR reduces the error along five of the six axes. Its larger effect is on the section structure. We measure this by a score that averages the errors in two-point correlation, chord lengths and pore or particle clusters, each divided by the difference between real volumes, so that 1 means as different as two sets of real volumes. SR lowers it from 2.91 to 1.14 for the anode and from 6.56 to 4.67 for the particles (trilinear enlargement: 2.07 and 6.08). The anode sections thus come close to the spread between real volumes. The particle sections do not: the four real volumes are so alike that small errors score high.

**Super-resolution also joins solid particles.** The largest connected body holds 21 ± 4% of the graphite after SR, against 11 ± 6% in the held-out volumes and 9 ± 2% in the enlarged LR volumes. For the long ellipsoids the shares are 12 ± 5%, 5 ± 1% and 8 ± 4%. The excess of the graphite thus arises entirely in SR, and more than half of that of the ellipsoids. The share varies widely between volumes, and with four volumes on each side the 95% confidence intervals of both differences still include zero, but the direction is the same in both materials, and merged graphite flakes and distorted or merged silicon particles are visible in Figure 3. The pore phase is a single connected network throughout, so this need not affect pore transport, but conduction through the solid could be overestimated. The volumes should not be used for solid-phase transport without checking the contacts.

### 3.5 A segmented micrograph

The third data set is one two-phase micrograph of 690 × 226 pixels, whose bright phase we treat as solid (Figure 6). It supplies all three planes, which assumes that the material looks the same in every direction. No 3D measurement exists, so only sections can be judged.

At source resolution, the pore fraction is 0.372 against 0.365 in real crops from the same depths, and the interface density, the share of neighboring voxels with different phases, is 0.0627 against 0.0629. The section score is 3.02, against 10.52 and 7.06 for nearest-neighbor and trilinear enlargement of the LR volumes (Table 4). The remaining distance is visible: the model draws the rounded particles and the pore network, but renders the fine debris of the micrograph as torn, streaked edges and leaves some particles merged.

The generated pore tortuosity factor is 2.01 ± 0.07, 1.89 ± 0.06 and 1.83 ± 0.06 along z, y and x. Since one image supplied all planes, similar values were expected; the z value is 10% above the x value, and without a 3D measurement we cannot say whether this reflects the depth variation in the image or an error of the model. We report these values as predictions, not as validated properties.

| Volumes | Score ↓ | Two-point | Chord | Cluster | Pore fraction | Interface density |
|---|---:|---:|---:|---:|---:|---:|
| Real crops | – | – | – | – | 0.365 ± 0.051 | 0.0629 ± 0.0046 |
| LR, nearest | 10.52 | 0.012 | 0.499 | 0.296 | 0.356 ± 0.006 | 0.0579 ± 0.0010 |
| LR, trilinear | 7.06 | 0.015 | 0.139 | 0.476 | 0.354 ± 0.006 | 0.0561 ± 0.0010 |
| SR | 3.02 | 0.006 | 0.067 | 0.193 | 0.372 ± 0.007 | 0.0627 ± 0.0011 |

<p align="center"><em>Table 4. Micrograph: sections of sixteen 128³ volumes against 128 real crops at the same depths. Score as in Section 3.4, but relative to the difference between two halves of the crops. ± is one standard deviation, over crops or volumes.</em></p>

<p align="center"><img src="assets/01-training-data.png" alt="Segmented micrograph with three example crops" width="690"></p>
<p align="center"><img src="assets/sr-sections.png" alt="Real crops and center sections of a generated volume enlarged by nearest-neighbor and trilinear upsampling and by the SR stage" width="620"></p>
<p align="center"><em>Figure 6. Top: the micrograph, the only training image, with 128² example crops. Below: real crops, and the center sections of one generated volume after nearest-neighbor, trilinear and learned upsampling.</em></p>

### 3.6 Imposing a measured plane

We tested plane conditioning on the LR model of the micrograph (Figure 7). A crop of the micrograph imposed at the center of a 64³ volume is matched in 95.0% of its voxels, against 54.7% for the same noise without conditioning. A plane taken from another generated volume is matched in 96.6%.

The influence reaches into the volume. With planes from a known generated volume, agreement with that volume is 87.1% one voxel from the plane, 73.9% at four voxels and 66.4% at twelve, still above the 55.1% found there without conditioning. With eight planes given out of 64, the unconditioned planes between them agree in 89.2% of voxels. This suggests that sections spaced a few voxels apart, as from serial sectioning, could be completed into a volume, but we did not test it with real sections.

The joint is not perfect. Next to the micrograph crop, the structure changes 1.25 times as fast as between ordinary neighboring sections, against 0.91 without conditioning: a slight seam. For planes from the model itself the value is 0.92.

<p align="center"><img src="assets/lr-anchor.png" alt="A micrograph crop imposed on a generated volume, and agreement with a known volume against distance and number of planes" width="900"></p>
<p align="center"><em>Figure 7. Plane conditioning. (a) Micrograph crop; (b) the generated plane at its position; (c) the same position without conditioning; right: sections at distance d. (d) Agreement with a known volume against the distance from one imposed plane; shading: ±1 standard deviation over 24 cases. (e) Agreement as more planes are imposed.</em></p>

## 4. Discussion

For two materials with opposite anisotropy, 2D sections carried enough information for a generator to reproduce the pore tortuosity factor along each axis within 2.1%. For comparison, assuming Bruggeman behavior would underestimate the through-plane tortuosity of the anode by a third. The test asks for more than plausible images: the property was never shown to the model, the reference volumes were unseen, and a model with a fixed directional bias would fail on one of the two materials.

Why should sections suffice, when the problem is under-determined in general? Sections in three orthogonal planes show the size, elongation and alignment of convex particles directly. We expect pore tortuosity at these porosities to depend mostly on this information. Contacts between particles are different: they are features of a few voxels, small errors create or remove them, and our second stage adds too many. One possible reason is that a section seldom cuts through a contact, so the critics see little evidence of an error; we did not test this. The pattern suggests a rule for use: trust pore properties governed by particle shape and packing, and verify those governed by contacts.

**Limitations.** Each result comes from one training run per stage and material. The confidence intervals cover the variation between volumes, not between training runs, so a retrained model could differ more than they suggest. We did not remove components one at a time, so we cannot attribute the result to any single loss or architectural choice, and we did not retrain a published method such as SliceGAN on these data, so we make no claim of superiority. The 3D truth is simulated: ellipsoids with random placement are simpler than real particles, and the sections are free of segmentation errors. The simulated materials provided many sections (512 and 1024 per plane), covering the training volumes completely, while the micrograph case, with a single image, has no 3D truth; accuracy with few sections and known truth is untested. Plane conditioning was tested only on the LR model of the micrograph, with crops of its own training image. The next steps are repeated training, a retrained baseline, and a real electrode with both sections and tomography.

## 5. Conclusion

A two-stage diffusion GAN trained only on 2D label sections generates 3D volumes whose pore tortuosity factor matches unseen volumes within 2.1% along every axis, for a flake-like and a columnar material. The volumes are not copies of the training sections, and measured planes can be imposed without retraining. Contacts between solid particles tend to be overestimated after super-resolution and must be checked before solid-phase transport is computed. Judging 2D-to-3D generators by a directional transport property on unseen volumes, rather than by sections alone, makes both the success and this failure visible.

## Appendix A. Data and implementation

**Simulated materials.** Ellipsoids are placed at random without overlap in volumes that are periodic along y and x. *Anode:* oblate graphite flakes (radius 24 pixels, aspect ratio 0.3, normals tilted from z with a standard deviation of 15°) with target fractions falling from 0.45 to 0.22 over depth, and silicon spheres (radius 10) rising from 0 to 0.20; sizes vary with a relative spread of 0.2. *Particles:* ellipsoids elongated threefold along z (fraction 0.33) and spheres of radius 10.25 (fraction 0.12). All 256 sections per axis of each training volume are training images. Training used seed 0, held-out volumes seed 1.

**Micrograph.** The provenance and pixel size of the image are unknown to us, so lengths are in pixels.

**Networks.** The denoisers have channel widths 16, 32, 64, 64 (about 1.85 million parameters). Critics are residual networks without normalization, with widths 32–256 in LR (about 2.05 million parameters each) and 32–128 in SR (0.54 million each).

**Training.** Crops of 128² source pixels are area-downsampled to 64² for LR. Each step generates one volume and scores 16 (LR) or 8 (SR) sections per plane. We use Adam with $\beta_1=0$, learning rate $2\times10^{-4}$ and $\gamma=0.5$. Over the first quarter of training a cosine schedule lowers the learning rate to a quarter and $\gamma$ to a tenth, raises $\beta_2$ from 0.9 to 0.99, and lengthens the average of the weights to a decay of 0.999. Loss weights are 10 for mirror balance and consistency (tolerance 0.005) and 0.1 for real transitions. LR trains for 20,000 and SR for 10,000 steps. The averaged weights of the last step are used in every case; no checkpoint was selected by its score. On one Apple GPU, LR took 128–247 minutes and SR 173–441 minutes, the shorter times with the faster code described next.

**Code versions.** Both stages of the micrograph and the anode LR stage were trained before the code was made faster on Apple GPUs, and both stages of the particles after it. The faster version was written to give the same results. The anode SR run stopped at step 4,162 and was resumed from its checkpoint with the faster version.

<p align="center"><img src="assets/lr-training.png" alt="Section score, its components and critic outputs during LR training" width="900"></p>
<p align="center"><img src="assets/sr-training.png" alt="Section score, mismatch with the LR input and critic outputs during SR training" width="900"></p>
<p align="center"><em>Figure A1. Training on the micrograph; top: LR, bottom: SR. The scores are those logged in training, on fewer crops than Table 4, and are not comparable with it. Gray: the initial schedule. SR drifts from its LR input as training proceeds (b, bottom).</em></p>

## Appendix B. Evaluation

**Volumes.** For each simulated material, eight LR volumes of 128³ voxels were generated from seeds 0–7, covering the full depth, and the first four were refined to 256³. No volume was discarded. No target fraction or profile was given.

**Tortuosity factor.** $\tau$ is defined by $D_{\text{eff}}=D\,\varepsilon/\tau$ and computed for steady diffusion through the pore phase between opposite faces with TauFactor [21, 22]. Generated and real volumes are solved at the same size and resolution.

**Confidence intervals.** The standard error of a difference combines the variances of the four generated and the four held-out volumes. Intervals use Student's t with three degrees of freedom, the smallest number the comparison allows, which makes them conservative. Each interval is for one axis, without correction for multiple comparisons.

**LR grid.** Compared at their own resolution with area-downsampled training volumes, LR volumes have a tortuosity factor 0.5–3.7% lower. The comparison is less direct than the one at source resolution, because averaging a volume over 2³ voxels differs from averaging sections over 2² pixels, on which LR was trained. We therefore draw conclusions only at source resolution.

**Section score.** Two-point correlation functions are compared at lags up to 16 voxels, chord-length distributions by total variation, and connected regions by their density and size. For the micrograph, volumes start at sixteen depths spread evenly over the image, and the real crops are taken at the same depths.

**Plane conditioning.** Planes from generated volumes: 24 cases (eight seeds, three axes). Micrograph crop: eight seeds at the central position. Multiple planes: four seeds.

## Code and data availability

Code, configurations, the micrograph, the simulator and the evaluation scripts are at https://github.com/phykn/diffusion-gan3d. The numbers behind every table are in [`paper/assets/`](assets/), and a test compares this text with them. The [script guide](../scripts/README.md#paper-evaluation) lists the commands that train the models, simulate the held-out volumes and reproduce the evaluation.

## References

[1] M. Ebner, D.-W. Chung, R. E. García, and V. Wood, “Tortuosity anisotropy in lithium-ion battery electrodes,” *Advanced Energy Materials*, vol. 4, no. 5, art. 1301278, 2014. [doi:10.1002/aenm.201301278](https://doi.org/10.1002/aenm.201301278)

[2] J. Landesfeind, J. Hattendorff, A. Ehrl, W. A. Wall, and H. A. Gasteiger, “Tortuosity determination of battery electrodes and separators by impedance spectroscopy,” *Journal of The Electrochemical Society*, vol. 163, no. 7, pp. A1373–A1387, 2016. [doi:10.1149/2.1141607jes](https://doi.org/10.1149/2.1141607jes)

[3] C. L. Y. Yeong and S. Torquato, “Reconstructing random media. II. Three-dimensional media from two-dimensional cuts,” *Physical Review E*, vol. 58, pp. 224–233, 1998. [doi:10.1103/PhysRevE.58.224](https://doi.org/10.1103/PhysRevE.58.224)

[4] Y. Jiao, F. H. Stillinger, and S. Torquato, “A superior descriptor of random textures and its predictive capacity,” *Proceedings of the National Academy of Sciences*, vol. 106, no. 42, pp. 17634–17639, 2009. [doi:10.1073/pnas.0905919106](https://doi.org/10.1073/pnas.0905919106)

[5] C. J. Gommes, Y. Jiao, and S. Torquato, “Microstructural degeneracy associated with a two-point correlation function and its information content,” *Physical Review E*, vol. 85, art. 051140, 2012. [doi:10.1103/PhysRevE.85.051140](https://doi.org/10.1103/PhysRevE.85.051140)

[6] R. Bostanabad, “Reconstruction of 3D microstructures from 2D images via transfer learning,” *Computer-Aided Design*, vol. 128, art. 102906, 2020. [doi:10.1016/j.cad.2020.102906](https://doi.org/10.1016/j.cad.2020.102906)

[7] J. Feng, Q. Teng, B. Li, X. He, H. Chen, and Y. Li, “An end-to-end three-dimensional reconstruction framework of porous media from a single two-dimensional image based on deep learning,” *Computer Methods in Applied Mechanics and Engineering*, vol. 368, art. 113043, 2020. [doi:10.1016/j.cma.2020.113043](https://doi.org/10.1016/j.cma.2020.113043)

[8] S. Kench and S. J. Cooper, “Generating three-dimensional structures from a two-dimensional slice with generative adversarial network-based dimensionality expansion,” *Nature Machine Intelligence*, vol. 3, no. 4, pp. 299–305, 2021. [doi:10.1038/s42256-021-00322-1](https://doi.org/10.1038/s42256-021-00322-1)

[9] C. Düreth, P. Seibert, D. Rücker, S. Handford, M. Kästner, and M. Gude, “Conditional diffusion-based microstructure reconstruction,” *Materials Today Communications*, vol. 35, art. 105608, 2023. [doi:10.1016/j.mtcomm.2023.105608](https://doi.org/10.1016/j.mtcomm.2023.105608)

[10] J. Phan, M. Sarmad, L. Ruspini, G. Kiss, and F. Lindseth, “Generating 3D images of material microstructures from a single 2D image: a denoising diffusion approach,” *Scientific Reports*, vol. 14, art. 6498, 2024. [doi:10.1038/s41598-024-56910-9](https://doi.org/10.1038/s41598-024-56910-9)

[11] K.-H. Lee and G. J. Yun, “Multi-plane denoising diffusion-based dimensionality expansion for 2D-to-3D reconstruction of microstructures with harmonized sampling,” *npj Computational Materials*, vol. 10, art. 99, 2024. [doi:10.1038/s41524-024-01280-z](https://doi.org/10.1038/s41524-024-01280-z)

[12] Z. Xiao, K. Kreis, and A. Vahdat, “Tackling the generative learning trilemma with denoising diffusion GANs,” in *International Conference on Learning Representations*, 2022.

[13] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in *Advances in Neural Information Processing Systems*, vol. 33, pp. 6840–6851, 2020.

[14] Y. Huang, A. Gokaslan, V. Kuleshov, and J. Tompkin, “The GAN is dead; long live the GAN! A modern GAN baseline,” in *Advances in Neural Information Processing Systems*, vol. 37, pp. 44177–44215, 2024. [doi:10.52202/079017-1402](https://doi.org/10.52202/079017-1402)

[15] A. Jolicoeur-Martineau, “The relativistic discriminator: a key element missing from standard GAN,” in *International Conference on Learning Representations*, 2019.

[16] T. Miyato and M. Koyama, “cGANs with projection discriminator,” in *International Conference on Learning Representations*, 2018.

[17] J. Ho, C. Saharia, W. Chan, D. J. Fleet, M. Norouzi, and T. Salimans, “Cascaded diffusion models for high fidelity image generation,” *Journal of Machine Learning Research*, vol. 23, no. 47, pp. 1–33, 2022.

[18] O. Bar-Tal, L. Yariv, Y. Lipman, and T. Dekel, “MultiDiffusion: Fusing diffusion paths for controlled image generation,” in *Proceedings of the 40th International Conference on Machine Learning*, PMLR 202, pp. 1737–1752, 2023.

[19] H. Chung, J. Kim, M. T. McCann, M. L. Klasky, and J. C. Ye, “Diffusion posterior sampling for general noisy inverse problems,” in *International Conference on Learning Representations*, 2023.

[20] A. Lugmayr, M. Danelljan, A. Romero, F. Yu, R. Timofte, and L. Van Gool, “RePaint: Inpainting using denoising diffusion probabilistic models,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 11461–11471, 2022.

[21] S. J. Cooper, A. Bertei, P. R. Shearing, J. A. Kilner, and N. P. Brandon, “TauFactor: An open-source application for calculating tortuosity factors from tomographic data,” *SoftwareX*, vol. 5, pp. 203–210, 2016. [doi:10.1016/j.softx.2016.09.002](https://doi.org/10.1016/j.softx.2016.09.002)

[22] S. Kench, I. Squires, and S. J. Cooper, “TauFactor 2: A GPU accelerated python tool for microstructural analysis,” *Journal of Open Source Software*, vol. 8, no. 88, art. 5358, 2023. [doi:10.21105/joss.05358](https://doi.org/10.21105/joss.05358)
