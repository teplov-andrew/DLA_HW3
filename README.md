# HiFi-GAN — нейросетевой вокодер

<p align="center">
  <a href="#ссылки">Ссылки</a> |
  <a href="#о-проекте">О проекте</a> |
  <a href="#установка">Установка</a> |
  <a href="#лицензия">Лицензия</a>
</p>

## Ссылки

- [Отчёт в CometML](https://www.comet.com/andrew-teplov/dla-hw3/reports/v3zFaovi3oNPZnOCRDFXSAWHY)
- [Логи обучения в CometML](https://www.comet.com/andrew-teplov/dla-hw3/view/new/panels) (я не могу сделать public)
- [Модель на Hugging Face](https://huggingface.co/rfs/DLA_NV/tree/main)
- [Демо в Google Colab](https://drive.google.com/file/d/1HohfXZBXCGXx7njbYrl_bTZcUoc49w-F/view?usp=sharing) 

## О проекте

Репозиторий содержит реализацию HiFi-GAN V1 для восстановления аудио из mel-спектрограмм. Модель обучена на LJSpeech 1.1. Для обучения и ресинтеза используется один mel-трансформ. Для синтеза из текста mel спектрограмму строит Tacotron2

Финальная модель обучалась в три этапа на сегментах 8k | 32k | 64k. Выбран чекпоинт 28-й эпохи последнего этапа по минимуму mel L1

| Mel L1 | WV-MOS ресинтеза | WV-MOS полного TTS |
| --- | --- | --- |
| 0.2473 | 4.0405 | 4.077 |

Метрики посчитаны на 100 отложенных записях LJSpeech

## Установка

Для обучения и запуска из командной строки используется Python 3.10. Зависимости описаны в `requirements.txt`, для Colab — в `requirements-colab.txt`

```bash
REPO_URL='https://github.com/teplov-andrew/DLA_HW3.git'
git clone "$REPO_URL" DLA_HW3
cd DLA_HW3
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Использование

### Данные

Распакуйте LJSpeech 1.1 в `dataset/`

```bash
mkdir -p dataset
tar -xjf LJSpeech-1.1.tar.bz2 -C dataset
```

```text
dataset/LJSpeech-1.1/
├── metadata.csv
└── wavs/
    └── LJ001-0001.wav
```

Для синтеза на своих текстах укажите папку `CustomDir` в `inferencer.data_dir`

```text
DATA_DIR/
└── transcriptions/
    ├── utterance-1.txt
    └── utterance-2.txt
```

### Обучение

Полный запуск обучения финальной модели из корня репозитория

```bash
export CUDA_VISIBLE_DEVICES=0

common=(-cn hifigan seed=42 dataloader.batch_size=32 optimizer.lr=3e-4
        trainer.n_epochs=30 trainer.save_period=5 writer.mode=offline)

# 8k с нуля
python train.py "${common[@]}" \
    datasets.train.segment_size=8192 \
    writer.run_name=hifigan_8k_30ep_weights &&

# 32k с весами после 30 эпох на 8k
python train.py "${common[@]}" \
    datasets.train.segment_size=32768 \
    writer.run_name=hifigan_32k_30ep_weights \
    trainer.from_pretrained="$PWD/saved/hifigan_8k_30ep_weights/checkpoint-epoch30.pth" &&

# 64k с весами после 30 эпох на 32k
python train.py "${common[@]}" \
    datasets.train.segment_size=65536 \
    writer.run_name=hifigan_64k_30ep_weights \
    trainer.from_pretrained="$PWD/saved/hifigan_32k_30ep_weights/checkpoint-epoch30.pth"
```

- Конфиг обучения находится в `src/configs/hifigan.yaml`. Параметры можно менять через Hydra, например `trainer.n_epochs=50`
- Веса финальной модели сохраняются в `saved/hifigan_64k_30ep_weights/model_best.pth`. Офлайн-логи Comet сохраняются в `saved/<run_name>/comet/`

### Инференс

Откройте ноутбук в Google Colab с GPU, укажите ссылку на ZIP с Яндекс Диска в `DATASET_URL` и запустите ячейки по порядку. Ноутбук скачивает чекпоинт, синтезирует речь, показывает аудио и mel-спектрограммы и считает WV-MOS

Те же шаги из командной строки. Подставьте имя репозитория модели на Hugging Face в `MODEL_REPO`

```bash
MODEL_REPO='OWNER/MODEL_REPO'
huggingface-cli download "$MODEL_REPO" model_best.pth --local-dir ckpt
```

```bash
# Синтез по папке с transcriptions/
python synthesize.py \
    inferencer.data_dir=data/custom \
    inferencer.from_pretrained=ckpt/model_best.pth \
    inferencer.save_path=predictions/custom

# Синтез одной фразы
python synthesize.py \
    'inferencer.text="A small bird was singing outside my window."' \
    inferencer.from_pretrained=ckpt/model_best.pth \
    inferencer.save_path=predictions/prompt

# Ресинтез одного WAV или папки с WAV
python synthesize.py \
    inferencer.audio_path=data/reference.wav \
    inferencer.from_pretrained=ckpt/model_best.pth \
    inferencer.save_path=predictions/resynthesis
```

### Метрики

`synthesize.py` сохраняет `metrics.json` рядом с WAV. В нём записаны WV-MOS для каждого сгенерированного файла и среднее по запуску

## Лицензия

[MIT](LICENSE)
