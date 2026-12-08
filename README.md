# phonetic-coverage-sv

Code for research on short-segment speaker verification that accounts for
*phonetic coverage*: which classes of speech sounds a recording actually
contains, how much each class tells us about the speaker as opposed to the
recording session, and how that should change the confidence of a
likelihood-ratio output.

Work in progress. Results will be added once they are reproducible from this
repository.

## Status

| Component | State |
|---|---|
| Evaluation: EER (ROC convex hull), minDCF, Cllr, min Cllr (PAV), bootstrap CIs | done, tested |
| VoxCeleb trial lists; session-controlled trial builder (same vs. cross video) | done, tested |
| Fixed-duration cropping; codec degradation (Opus, G.711, GSM, telephone band) | done, tested |
| Frozen SSL / speaker-encoder feature extraction | planned |
| Phonetic alignment and per-class analysis | planned |
| Coverage-gated pooling and calibrated scoring | planned |

## Setup

```bash
uv sync
uv run pytest
```

Codec tests need `ffmpeg` built with `libopus` and `libgsm`.

## Data

No audio is distributed here. Datasets are obtained from their official
sources under their own licences:

- VoxCeleb1 and VoxCeleb2 — https://www.robots.ox.ac.uk/~vgg/data/voxceleb/
- MUSAN — https://www.openslr.org/17/
- RIRS_NOISES — https://www.openslr.org/28/

Dataset roots are read from environment variables (see
`configs/paths.example.env`), so no machine-specific paths live in the code.

## Licence

MIT. See `LICENSE`.
