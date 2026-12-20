# Diffusion-GAN 3D

Generate 3D microstructures from **2D label images**, without measured 3D training targets.
Learn the appearance of real sections, guide generation with known planes,
and build larger or higher-resolution volumes.

[Install](#install) · [Run and inspect](scripts/README.md) · [Method & experiments](paper/README.md)

| 2D training image and example crops | Generated HR volume (128³) |
| :---: | :---: |
| <img src="paper/assets/01-training-data.png" alt="Labeled 2D microstructure with example training crops" width="360"> | <img src="paper/assets/sr-volume.png" alt="Generated 128-cubed HR microstructure with a cutaway view" width="320"> |

The volume comes from the default-sample run in [the paper](paper/README.md); one voxel
spans one source pixel.

- **2D → 3D:** train from categorical sections in the `xy`, `xz`, and `yz` planes.
- **Plane anchors:** steer generation toward known sections by posterior sampling.
- **Larger outputs:** combine overlapping tiles; refine with a separate super-resolution model.

## Install

Use Python 3.11+. Install the [PyTorch build](https://pytorch.org/get-started/locally/) for
your GPU (CUDA or Apple MPS) or CPU first, then the rest:

```bash
git clone https://github.com/phykn/diffusion-gan3d.git
cd diffusion-gan3d
python -m venv .venv
source .venv/bin/activate   # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train

Training has two stages. The **LR** (low-resolution) model generates the structure from
noise at `lr_size` voxels per `sr_size` source pixels (64 per 128 in the real sample).
The **SR** (super-resolution) model then refines LR volumes to the source resolution,
`sr_size / lr_size` times finer (an integer of 2 or more).

```bash
python scripts/check/01_dataset.py --sample real
python train.py real --run-dir "run/my-run"
python scripts/check/02_generate.py --run my-run
python scripts/check/04_hr.py --run my-run
```

`train.py` trains LR, then SR on frozen LR volumes. `--run-dir NAME` writes `NAME-lr` and
`NAME-sr` and skips a finished stage on rerun. Each `generator.pt` holds the EMA weights
of the last step; checkpoints keep a copy of every saved step.
`python train.py --help` lists the flags; see also
[Training options](scripts/README.md#training-options) and
[Save and resume](scripts/README.md#save-and-resume).

### Samples

A sample is one file in [config/samples/](config/samples/); copy
[real.yaml](config/samples/real.yaml) to add one; `anode` and `particles` train on
simulated data ([Synthetic data](scripts/README.md#synthetic-data)). A sample names folders of 2D uint8 label
images for the `xy`, `xz`, and `yz` planes (phases `0..K-1`, phase 0 pore), the crop
size `sr_size` and its LR size `lr_size`, and single settings to change per stage under
`tune`. Each field is described in [Sample fields](scripts/README.md#sample-fields); how
to prepare side images is in [Side images](scripts/README.md#side-images).
`python train.py real --show` prints every setting of both stages.

## Web interface

Start the backend with an SR run, then the frontend in another terminal (Node.js 20.19+ or 22.12+):

```bash
python app/backend/run.py --weight "run/my-run-sr"
```

Each request generates an LR volume with the LR model stored in the SR run
(`--lr-weight` picks another LR export) and refines it. The page shows the phase
fractions and the pore tortuosity along z, y and x of the result.

```bash
cd app/frontend
npm ci
npm run dev
```

Open the URL Vite prints (`API_URL=http://HOST:PORT` for another backend). After
`npm run build`, a restarted backend serves the page itself at http://127.0.0.1:8000
(`--host` and `--port` change it).

## Python API

[src/api.py](src/api.py) provides `LowResolutionAPI`, `PlaneAnchor`, and
`SuperResolutionAPI`. Volumes are `(z, y, x)`.

```python
from src.api import LowResolutionAPI, SuperResolutionAPI

lr = LowResolutionAPI("run/my-run-lr")  # a run directory or its generator.pt
labels = lr.generate(shape=(96, 64, 64), seed=1)  # uint8 phase labels, LR voxels
sr = SuperResolutionAPI("run/my-run-sr")
high = sr.refine(labels, seed=1)  # (192, 128, 128) at the default 2x
```

LR does the structure and every condition; SR only adds resolution. Conditions act at
generation by posterior sampling (DPS); the model never trains on them:

- `anchors=[PlaneAnchor(image, plane="xz", at=10, position=None)]` follows a known
  section: `image` is LR labels or fractions (`lr.prepare_image` turns a source-resolution
  label image into them), `at` is its index along the plane's normal, `position` its
  top-left corner in the plane (centered when None). Coordinates are voxels of the whole
  volume; an image larger than the plane is an error.
- `fractions=[...]` (one per phase, sum 1) sets the phase fractions of the volume;
  `profile={"interpolation": "linear", "points": [[0.0, [...]], [1.0, [...]]]}` sets
  them over depth, 0 at the coating surface and 1 at the substrate.
- `guidance` is the strength of all of them (0 turns them off).
- `depth_origin` places the top of the volume in the coating, in source pixels from its
  surface (default 0); rows beyond the coating keep the depth of its nearest face.

Set the output with `blocks` or `shape`. Unset `guidance` and `overlap` come from
[config/generation.yaml](config/generation.yaml). SR tiles at the training size (`tile_size` changes
it). `generate_probs` and `refine_probs` return phase fractions; `estimate_memory` and
`check_memory` check a request against free memory.

Generated volumes are plausible samples, not measurements of an unknown 3D specimen.

Train new weights for v4 exports and checkpoints.

[MIT License](LICENSE)
