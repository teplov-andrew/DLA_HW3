import random
from pathlib import Path

import torch
import torchaudio
from hydra.utils import to_absolute_path
from torch.nn.functional import pad
from torch.utils.data import Dataset

from src.transforms.mel_spectrogram import MelSpectrogram


class LJSpeechDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        mel_transform: MelSpectrogram,
        split: str,
        validation_size: int,
        split_seed: int,
        segment_size: int | None = None,
    ):
        self.data_dir = Path(to_absolute_path(data_dir))
        self.mel_transform = mel_transform
        self.segment_size = segment_size

        index = []
        with (self.data_dir / "metadata.csv").open(encoding="utf-8") as metadata:
            for line in metadata:
                utterance_id, _, text = line.rstrip("\n").split("|", 2)
                index.append((utterance_id, text))

        random.Random(split_seed).shuffle(index)
        split_slices = {
            "train": slice(validation_size, None),
            "val": slice(validation_size),
        }
        self.index = index[split_slices[split]]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        utterance_id, text = self.index[index]
        audio_path = self.data_dir / "wavs" / f"{utterance_id}.wav"
        audio, _ = torchaudio.load(str(audio_path), backend="soundfile")

        if self.segment_size is not None:
            if audio.shape[-1] < self.segment_size:
                audio = pad(audio, (0, self.segment_size - audio.shape[-1]))
            start = torch.randint(audio.shape[-1] - self.segment_size + 1, ()).item()
            audio = audio[:, start : start + self.segment_size].contiguous()

        mel = self.mel_transform(audio).squeeze(0)
        return {
            "audio": audio,
            "mel": mel,
            "utterance_id": utterance_id,
            "text": text,
        }
