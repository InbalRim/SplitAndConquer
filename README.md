# Split and Conquer Partial Deepfake Speech

**A boundary-aware framework for detecting and localizing partially spoofed speech.**

Split and Conquer reformulates partial deepfake speech detection as two complementary tasks:

1. **Boundary detection:** Identify transitions between bona fide and spoofed speech.
2. **Segment classification:** Determine the authenticity of each segment using its acoustic context.

By separating localization from classification, the framework can exploit longer, authenticity-homogeneous speech regions while retaining fine-grained temporal resolution.

This repository provides the pretrained checkpoints and inference code for the best-performing single-model pair presented in the paper.

## Method overview

Given an input waveform, the framework performs three steps:

```text
Input audio
    |
    v
Boundary detector
    |
    v
Authenticity boundaries
    |
    v
Audio segmentation
    |
    v
Segment classifier
    |
    v
Bona fide / spoof labels with timestamps
```


## Results

### Full ensemble


| Dataset | Evaluation resolution | EER |
|---|---|---:|
| PartialSpoof | 20 ms | **6.55%** |
| PartialSpoof | Utterance | **0.58%** |
| HAD | 20 ms | **0.01%** |

On PartialSpoof, the ensemble achieves 95.75% precision, 93.44% recall, and 94.58% F1 at the 20 ms resolution.

The paper also reports the lowest EER among the compared systems at resolutions from 40 ms to 640 ms and at the utterance level. Comparisons include MRM, IFBDN, and CFPRF.

### Released checkpoints

The checkpoints in this repository correspond to the best-performing single-model pair, which achieves **7.809% frame-level EER** on PartialSpoof.

The full ensemble is not included in this release.

## Pretrained checkpoints

| Checkpoint | Model | Configuration |
|---|---|---|
| `checkpoints/boundary.pt` | Boundary detector | XLS-R 128, MaskedSpec |
| `checkpoints/classifier.pt` | Segment classifier | XLS-R 128, MaskedSpec, 4-second input |

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run inference

```bash
python predict.py utterance.wav
```

### 3. Interpret the output

The script returns one line per detected segment, containing:

- Start and end timestamps.
- Segment authenticity score.
- Predicted label (`bona fide` or `spoof`).

Higher segment scores indicate greater confidence that the segment is bona fide.


### Inference details

- **Boundary scores:** One score is produced every 20 ms. Higher scores indicate stronger evidence of an authenticity transition.
- **Segment scores:** Higher scores indicate stronger evidence of bona fide speech.
- **Segment length:** The classifier operates on 4-second inputs. Short segments are reflection-padded, while longer segments are center-cropped.

## Citation

If you use this code or the pretrained checkpoints in your research, please cite our paper:

```bibtex
@article{rimon_split_2026,
  title   = {Split and Conquer: Partial Deepfake Speech},
  author  = {Rimon, Inbal and Gal, Oren and Permuter, Haim},
  year    = {2026}
}
```
