"""Score one utterance with the released boundary detector and segment classifier.

    python predict.py utterance.wav
"""

import sys

import torch

from model import (
    SAMPLE_RATE,
    boundary_scores,
    load_boundary,
    load_classifier,
    read_wav,
    segment_score,
    segments_from_boundaries,
)


def main(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wave = read_wav(path)
    boundary = load_boundary(device)
    frames = boundary_scores(boundary, wave)
    del boundary
    spans = segments_from_boundaries(wave, frames)
    classifier = load_classifier(device)
    print(f"file {path}")
    print(f"duration {wave.numel() / SAMPLE_RATE:.2f}s  boundary frames {frames.numel()}  segments {len(spans)}")
    for start, end in spans:
        value = segment_score(classifier, wave[start:end])
        label = "bona fide" if value > 0 else "spoof"
        print(f"  {start / SAMPLE_RATE:7.2f}-{end / SAMPLE_RATE:7.2f}s  {value:8.3f}  {label}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python predict.py utterance.wav")
    main(sys.argv[1])
