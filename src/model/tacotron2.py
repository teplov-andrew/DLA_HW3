from pathlib import Path

from huggingface_hub import snapshot_download
from speechbrain.inference.TTS import Tacotron2
from torch import nn


class Tacotron2Mel(nn.Module):
    def __init__(self, source, revision, device):
        super().__init__()
        model_dir = snapshot_download(
            repo_id=source,
            revision=revision,
            cache_dir=Path.home() / ".cache" / "huggingface" / "hub",
            allow_patterns=["hyperparams.yaml", "model.ckpt"],
            token=False,
        )
        self.model = Tacotron2.from_hparams(
            source=model_dir, run_opts={"device": device}
        )

    def forward(self, text):
        mel, lengths, _ = self.model.encode_text(text)
        return mel[..., : lengths[0].item()]
