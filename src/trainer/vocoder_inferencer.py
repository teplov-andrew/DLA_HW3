import re

import soundfile as sf
import torch
import torchaudio
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.utils.io_utils import write_json


def split_text(text):
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        words = sentence.split()
        while len(words) > 20:
            breaks = [
                i for i in range(10, 20) if words[i - 1].endswith((",", ":", ";"))
            ]
            cut = breaks[-1] if breaks else 18
            parts.append((" ".join(words[:cut]), 0.12))
            words = words[cut:]
        parts.append((" ".join(words), 0.18))
    return parts


class VocoderInferencer:
    def __init__(self, model, mel_transform, metrics, device, save_path):
        self.model = model
        self.mel_transform = mel_transform
        self.metrics = metrics
        self.device = device
        self.save_path = save_path
        self.sample_rate = mel_transform.config.sr

    @torch.inference_mode()
    def run_inference(self, audio_path):
        if audio_path.is_dir():
            paths = sorted(audio_path.glob("*.wav"))
        else:
            paths = [audio_path]

        if not paths:
            raise ValueError(f"No WAV files in {audio_path}")

        return self._save_results(self._resynthesize(paths), len(paths))

    @torch.inference_mode()
    def run_text_inference(self, utterances, acoustic_model):
        return self._save_results(
            self._synthesize(utterances, acoustic_model), len(utterances)
        )

    def _resynthesize(self, paths):
        for path in paths:
            audio, sample_rate = torchaudio.load(str(path), backend="soundfile")
            audio = audio.mean(dim=0, keepdim=True)
            if sample_rate != self.sample_rate:
                audio = torchaudio.functional.resample(
                    audio, sample_rate, self.sample_rate
                )

            length = audio.shape[-1]
            mel = self.mel_transform(audio).to(self.device)
            generated_audio = self.model(mel)[..., :length]
            yield path.stem, generated_audio

    def _synthesize(self, utterances, acoustic_model):
        for item in utterances:
            parts = split_text(item["text"])
            audio_parts = []
            for index, (text, pause) in enumerate(parts):
                mel = acoustic_model(text).to(self.device)
                audio = self.model(mel)
                audio_parts.append(audio)
                if index + 1 < len(parts):
                    pause_length = round(pause * self.sample_rate)
                    silence = audio.new_zeros((*audio.shape[:-1], pause_length))
                    audio_parts.append(silence)
            generated_audio = torch.cat(audio_parts, dim=-1)
            yield item["utterance_id"], generated_audio

    def _save_results(self, generated, total):
        self.save_path.mkdir(parents=True, exist_ok=True)
        tracker = MetricTracker(*(metric.name for metric in self.metrics))
        utterances = {}
        for utterance_id, generated_audio in tqdm(
            generated, total=total, desc="synthesize"
        ):
            length = generated_audio.shape[-1]
            output_path = self.save_path / f"{utterance_id}.wav"
            with output_path.open("xb") as output_file:
                sf.write(
                    output_file,
                    generated_audio[0, 0].cpu().numpy(),
                    self.sample_rate,
                    format="WAV",
                    subtype="PCM_16",
                )

            scores = {}
            for metric in self.metrics:
                score = metric(generated_audio=generated_audio, audio_length=[length])
                scores[metric.name] = score
                tracker.update(metric.name, score)
            utterances[utterance_id] = scores

        result = {
            "count": len(utterances),
            "mean": tracker.result(),
            "utterances": utterances,
        }
        write_json(result, self.save_path / "metrics.json")
        return result
