# Split and Conquer Partial Deepfake Speech

**Split and Conquer Partial Deepfake Speech** introduces a framework for detecting and localizing **partial deepfake speech**, where only a portion of an otherwise genuine utterance is manipulated. The proposed approach **decomposes speech into acoustically consistent segments and performs segment-level deepfake detection**, enabling accurate identification of manipulated regions while simultaneously determining their temporal boundaries.

### Flow

```text
Speech
  ↓
Boundary Detection
  ↓
Segment-level Deepfake Detection
  ↓
Detection + Temporal Localization
```

The proposed framework is designed to handle manipulations affecting only **individual words, phrases, or temporal regions**, rather than assuming that an entire recording is either bona fide or spoofed.

## Key Results

Our method achieves **state-of-the-art performance** on the **PartialSpoof** and **Half-Truth (HAD)** benchmarks.

| Dataset | Resolution | EER ↓ | F1 ↑ |
|---|---:|---:|---:|
| **PartialSpoof** | **20 ms** | **6.55%** | **94.58%** |
| **PartialSpoof** | **Utterance-level** | **0.58%** | — |
| **Half-Truth (HAD)** | **20 ms** | **0.01%** | **99.99%** |

### PartialSpoof — Temporal Localization

Our method also achieves substantial improvements in temporal forgery localization:

| Metric | Result |
|---|---:|
| **mAP** | **71.27** |
| **AP@0.5** | **78.51** |
| **AP@0.75** | **72.06** |
| **AP@0.9** | **63.93** |
| **AP@0.95** | **56.72** |
| **AR@1** | **28.19** |
| **AR@5** | **76.41** |
| **AR@10** | **85.85** |
| **AR@20** | **87.42** |

## Citation

```bibtex
@article{rimon2026split,
  title={Split and Conquer Partial Deepfake Speech},
  author={Rimon, Inbal and Gal, Oren and Permuter, Haim},
  journal={arXiv preprint arXiv:2604.02913},
  year={2026}
}
```

## Links

[Paper on arXiv](https://arxiv.org/abs/2604.02913)

