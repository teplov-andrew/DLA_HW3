import re
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio
from IPython.display import Audio, display


def download_yadisk_file(public_url, destination):
    script = Path(__file__).parent / "scripts" / "download_yadisk.rb"
    subprocess.run(
        ["ruby", str(script), public_url, str(destination)],
        check=True,
    )


def download_dataset(public_url, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as staging:
        archive_path = Path(staging) / "dataset.zip"
        download_yadisk_file(public_url, archive_path)

        extracted = Path(staging) / "extracted"
        with ZipFile(archive_path) as archive:
            archive.extractall(extracted)

        transcription = next(extracted.rglob("transcriptions/[!.]*.txt"))
        destination = Path(mkdtemp(prefix="test-", dir=output_dir))
        return transcription.parent.parent.rename(destination / "dataset")


def load_audio(path, sample_rate):
    audio, original_rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.mean(axis=1))
    return torchaudio.functional.resample(wave, original_rate, sample_rate)


def show_audio(items, mel_transform):
    sample_rate = mel_transform.config.sr
    plot_data = []
    for title, path in items:
        wave = load_audio(path, sample_rate)
        with torch.inference_mode():
            mel = mel_transform(wave[None])[0].numpy()
        plot_data.append((title, wave.numpy(), mel))
        print(title)
        display(Audio(filename=str(path)))

    top = max(mel.max() for _, _, mel in plot_data)
    fig, axes = plt.subplots(
        2, len(items), figsize=(min(5 * len(items), 14), 3.5), squeeze=False
    )
    for (title, wave, mel), (wave_ax, mel_ax) in zip(plot_data, axes.T):
        duration = len(wave) / sample_rate
        wave_ax.plot(np.arange(len(wave)) / sample_rate, wave, linewidth=0.5)
        wave_ax.set(title=title, ylabel="Амплитуда", xlim=(0, duration), ylim=(-1, 1))
        mel_ax.imshow(
            mel,
            aspect="auto",
            origin="lower",
            extent=(0, duration, 0, mel.shape[0]),
            vmin=mel_transform.config.pad_value,
            vmax=top,
            cmap="magma",
        )
        mel_ax.set(xlabel="Время, с", ylabel="Mel-канал")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def split_phrases(phrases):
    utterances = []
    grade_parts = {}
    for index, phrase in enumerate(phrases, 1):
        name = f"grade-{index}"
        parts = []
        for sentence in re.split(r"(?<=[.!?])\s+", phrase):
            words = sentence.split()
            while len(words) > 20:
                breaks = [
                    i for i in range(10, 20) if words[i - 1].endswith((",", ":", ";"))
                ]
                cut = breaks[-1] if breaks else 18
                parts.append((" ".join(words[:cut]), 0.12))
                words = words[cut:]
            parts.append((" ".join(words), 0.18))

        grade_parts[name] = []
        for part_index, (text, pause) in enumerate(parts, 1):
            utterance_id = f"{name}-{part_index:02}"
            utterances.append({"utterance_id": utterance_id, "text": text})
            grade_parts[name].append((utterance_id, pause))
    return utterances, grade_parts


def merge_grade_audio(grade_parts, part_dir, output_dir, sample_rate):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, parts in grade_parts.items():
        samples = []
        for index, (part, pause) in enumerate(parts):
            audio, _ = sf.read(part_dir / f"{part}.wav", dtype="float32")
            samples.append(audio)
            if index < len(parts) - 1:
                samples.append(np.zeros(round(sample_rate * pause), dtype=np.float32))
        sf.write(output_dir / f"{name}.wav", np.concatenate(samples), sample_rate)


@torch.inference_mode()
def measure_rtf(generator, mel, sample_rate):
    audio = generator(mel)
    times = []
    for _ in range(5):
        if mel.is_cuda:
            torch.cuda.synchronize(mel.device)
        start = perf_counter()
        generator(mel)
        if mel.is_cuda:
            torch.cuda.synchronize(mel.device)
        times.append(perf_counter() - start)
    return median(times) / (audio.shape[-1] / sample_rate)
