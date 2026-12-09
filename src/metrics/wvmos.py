import librosa
import torch
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from src.metrics.base_metric import BaseMetric

WEIGHTS_URL = "https://zenodo.org/record/6201162/files/wav2vec2.ckpt?download=1"
WEIGHTS_FILENAME = "wvmos-vcc2018.ckpt"
WVMOS_SAMPLE_RATE = 16000


class WVMOSModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = Wav2Vec2Config()
        self.encoder = Wav2Vec2Model(config)
        self.dense = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, audio):
        features = self.encoder(audio).last_hidden_state
        return self.dense(features).mean(dim=(1, 2))


class WVMOSMetric(BaseMetric):
    def __init__(self, sample_rate, device, name="wvmos"):
        super().__init__(name=name)
        self.sample_rate = sample_rate
        self.device = device
        self.feature_extractor = Wav2Vec2FeatureExtractor(
            sampling_rate=WVMOS_SAMPLE_RATE
        )

        checkpoint = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL,
            file_name=WEIGHTS_FILENAME,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = {}
        for key, value in checkpoint["state_dict"].items():
            state_dict[key.removeprefix("model.")] = value

        self.model = WVMOSModel()
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, generated_audio, audio_length, **batch):
        scores = []
        for audio, length in zip(generated_audio, audio_length):
            signal = audio[0, : int(length)].float().cpu().numpy()
            signal = librosa.resample(
                signal, orig_sr=self.sample_rate, target_sr=WVMOS_SAMPLE_RATE
            )
            inputs = self.feature_extractor(
                signal,
                sampling_rate=WVMOS_SAMPLE_RATE,
                return_tensors="pt",
            ).input_values
            scores.append(self.model(inputs.to(self.device)).item())

        return sum(scores) / len(scores)
