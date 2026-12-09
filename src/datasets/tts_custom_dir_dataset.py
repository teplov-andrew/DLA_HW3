from pathlib import Path

from hydra.utils import to_absolute_path
from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir):
        transcription_dir = Path(to_absolute_path(data_dir)) / "transcriptions"
        self.paths = sorted(transcription_dir.glob("*.txt"))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        text = path.read_text(encoding="utf-8").strip()
        return {"utterance_id": path.stem, "text": text}
