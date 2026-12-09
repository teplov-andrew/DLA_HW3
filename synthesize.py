from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate, to_absolute_path
from omegaconf import OmegaConf

from src.trainer.vocoder_inferencer import VocoderInferencer
from src.utils.init_utils import set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    audio_path = config.inferencer.audio_path
    text = config.inferencer.text

    set_random_seed(config.inferencer.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = to_absolute_path(config.inferencer.from_pretrained)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = OmegaConf.create(checkpoint["config"])
    model = instantiate(model_config.model.generator)
    model.load_state_dict(checkpoint["generator"])
    del checkpoint
    model.to(device).eval()

    mel_transform = instantiate(model_config.audio)
    metrics = []
    for metric_config in config.metrics.inference:
        metric = instantiate(metric_config, device=device, sample_rate=mel_transform.config.sr)
        metrics.append(metric)

    inferencer = VocoderInferencer(
        model=model,
        mel_transform=mel_transform,
        metrics=metrics,
        device=device,
        save_path=Path(to_absolute_path(config.inferencer.save_path)),
    )

    if audio_path is not None:
        result = inferencer.run_inference(Path(to_absolute_path(audio_path)))
    else:
        if text is None:
            utterances = instantiate(config.datasets.custom)
        else:
            utterances = [{"utterance_id": "prompt", "text": str(text)}]
        acoustic_model = instantiate(config.acoustic_model, device=device).eval()
        result = inferencer.run_text_inference(utterances, acoustic_model)

    for name, value in result["mean"].items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
