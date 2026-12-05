import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict], pad_value: float):
    audio = []
    mels = []
    audio_lengths = []
    mel_lengths = []
    utterance_ids = []
    texts = []

    for item in dataset_items:
        waveform = item["audio"].squeeze(0)
        mel = item["mel"].transpose(0, 1)

        audio.append(waveform)
        mels.append(mel)
        audio_lengths.append(waveform.shape[0])
        mel_lengths.append(mel.shape[0])
        utterance_ids.append(item["utterance_id"])
        texts.append(item["text"])

    audio_lengths = torch.tensor(audio_lengths)
    mel_lengths = torch.tensor(mel_lengths)

    padded_audio = pad_sequence(audio, batch_first=True).unsqueeze(1)
    padded_mels = pad_sequence(mels, batch_first=True, padding_value=pad_value)
    padded_mels = padded_mels.transpose(1, 2).contiguous()

    batch = {
        "audio": padded_audio,
        "audio_length": audio_lengths,
        "mel": padded_mels,
        "mel_length": mel_lengths,
        "utterance_id": utterance_ids,
        "text": texts,
    }
    return batch
