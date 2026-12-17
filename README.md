# Split and Conquer: Partial Deepfake Speech

Checkpoints for **Split and Conquer Partial Deepfake Speech**, Inbal Rimon (Ben-Gurion University of the Negev), Oren Gal (University of Haifa), and Haim Permuter (Ben-Gurion University of the Negev). Submitted to *Speech Communication*.

A boundary detector finds authenticity transitions. A segment classifier then labels each region between those cuts. This release is the single best pair, not the full ensemble.

## Paper results

The fused system (9 boundary detectors and 18 classifiers) reports:

| Evaluation | Result |
|---|---|
| PartialSpoof, 20 ms frame EER | **6.55%** (precision 95.75, recall 93.44, F1 94.58) |
| PartialSpoof, 40 ms to 640 ms and utterance | Lowest EER of the compared systems; utterance EER **0.58%** |
| HAD, 20 ms frame EER | **0.01%** |

Compared systems are MRM, IFBDN, and CFPRF. The two checkpoints below are the single-model pair from the paper, at **7.809%** frame EER on PartialSpoof.

## Checkpoints

| File | Model |
|---|---|
| `checkpoints/boundary.pt` | XLS-R 128 boundary detector, MaskedSpec |
| `checkpoints/classifier.pt` | XLS-R 128 segment classifier, MaskedSpec, 4 s |

Each file is about 1.2 GB (use Git LFS). A positive boundary score is a transition, one frame every 20 ms. A positive segment score is bona fide. Audio is converted to mono 16 kHz. Segments are reflection-padded or center-cropped to 4 s.

```bash
pip install -r requirements.txt
python predict.py utterance.wav
```

Each output line is `start-end`, the segment score, and `bona fide` or `spoof`. A GPU is recommended; CPU inference also runs.

```python
from model import load_boundary, load_classifier, read_wav
from model import boundary_scores, segment_score, segments_from_boundaries

wave = read_wav("utterance.wav")
frames = boundary_scores(load_boundary(), wave)
classifier = load_classifier()
for start, end in segments_from_boundaries(wave, frames):
    print(start, end, segment_score(classifier, wave[start:end]))
```
