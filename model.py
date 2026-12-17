"""Load the single best Split-and-Conquer checkpoints.

boundary.pt scores 20 ms frames. A positive score is a transition.
classifier.pt scores one segment. A positive score is bona fide.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torchaudio

ROOT = Path(__file__).resolve().parent
BOUNDARY_CKPT = ROOT / "checkpoints" / "boundary.pt"
CLASSIFIER_CKPT = ROOT / "checkpoints" / "classifier.pt"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 320
SEGMENT_SAMPLES = 64600


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)


def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, downsample):
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet(nn.Module):
    def __init__(self, per_frame):
        super().__init__()
        self.per_frame = per_frame
        self.proj = nn.Linear(1024, 128)
        self.conv1 = conv3x3(1, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.in_channels = 16
        stride = (1, 2) if per_frame else 2
        self.layer1 = self._make_layer(16, 3, (1, 1))
        self.layer2 = self._make_layer(32, 4, stride)
        self.layer3 = self._make_layer(64, 6, stride)
        self.layer4 = self._make_layer(128, 3, stride)
        self.batchnorm1 = nn.BatchNorm2d(16)
        self.batchnorm2 = nn.BatchNorm2d(32)
        self.batchnorm3 = nn.BatchNorm2d(64)
        self.batchnorm4 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((None, 1) if per_frame else (1, 1))
        if per_frame:
            self.fc = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.5), nn.Linear(128, 2))
        else:
            self.fc = nn.Sequential(
                nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 2)
            )

    def _make_layer(self, channels, blocks, stride):
        downsample = None
        if stride != (1, 1) or self.in_channels != channels:
            downsample = nn.Sequential(
                conv1x1(self.in_channels, channels, stride),
                nn.BatchNorm2d(channels),
            )
        layers = [Block(self.in_channels, channels, stride, downsample)]
        self.in_channels = channels
        for _ in range(1, blocks):
            layers.append(Block(channels, channels, (1, 1), None))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.proj(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.batchnorm1(self.layer1(x))
        x = self.batchnorm2(self.layer2(x))
        x = self.batchnorm3(self.layer3(x))
        x = self.batchnorm4(self.layer4(x))
        x = self.avgpool(x)
        if self.per_frame:
            x = self.fc(x.squeeze(-1).transpose(1, 2))
            return x.transpose(1, 2)
        return self.fc(torch.flatten(x, 1))


class SplitAndConquer(nn.Module):
    def __init__(self, per_frame):
        super().__init__()
        self.per_frame = per_frame
        self.wav2vec2 = torchaudio.pipelines.WAV2VEC2_XLSR_300M.get_model()
        self.classifier = ResNet(per_frame)

    def forward(self, wave):
        features, _ = self.wav2vec2(wave)
        return self.classifier(features.unsqueeze(1))


def preemphasis(wave):
    out = wave.clone()
    out[1:] = wave[1:] - 0.97 * wave[:-1]
    return out


def fit_segment(wave, length=SEGMENT_SAMPLES):
    """Center-crop a long segment, or reflect-pad a short one, to 4 s."""
    wave = wave.reshape(-1)
    n = int(wave.numel())
    if n == length:
        return wave
    if n > length:
        start = (n - length) // 2
        return wave[start : start + length]
    if n < 2:
        return wave[:1].repeat(length)
    padded = torch.nn.functional.pad(wave[None, :], (0, n - 1), mode="reflect").squeeze(0)
    return padded.repeat(int(length / ((n - 1) * 2)) + 3)[:length]


def score(logits):
    logp = torch.log_softmax(logits, dim=1)
    return logp[:, 1] - logp[:, 0]


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)


def load_boundary(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SplitAndConquer(per_frame=True).to(device).eval()
    load_weights(model, BOUNDARY_CKPT)
    return model


def load_classifier(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SplitAndConquer(per_frame=False).to(device).eval()
    load_weights(model, CLASSIFIER_CKPT)
    return model


def read_wav(path):
    wave, sr = torchaudio.load(path)
    wave = wave.mean(dim=0)
    if sr != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
    return wave


@torch.no_grad()
def boundary_scores(model, wave):
    device = next(model.parameters()).device
    wave = preemphasis(wave.reshape(-1).to(device))
    return score(model(wave[None, :]))[0].cpu()


@torch.no_grad()
def segment_score(model, wave):
    device = next(model.parameters()).device
    wave = fit_segment(preemphasis(wave.reshape(-1).to(device)))
    return float(score(model(wave[None, :]))[0].cpu())


def segments_from_boundaries(wave, frame_scores):
    """Cut the waveform at positive boundary frames. Times are in samples."""
    cuts = (frame_scores > 0).nonzero(as_tuple=False).flatten()
    edges = [0]
    for frame in cuts.tolist():
        sample = min(int(frame) * FRAME_SAMPLES, wave.numel())
        if sample > edges[-1]:
            edges.append(sample)
    if edges[-1] != wave.numel():
        edges.append(wave.numel())
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
