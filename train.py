import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import Subset

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.trainer.vocoder_trainer import VocoderTrainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="baseline")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    if config.trainer.get("task") == "vocoder":
        train_vocoder(config)
        return

    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup text_encoder
    text_encoder = instantiate(config.text_encoder)

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, text_encoder, device)

    # build model architecture, then print to console
    model = instantiate(config.model, n_tokens=len(text_encoder)).to(device)
    logger.info(model)

    # get function handles of loss and metrics
    loss_function = instantiate(config.loss_function).to(device)

    metrics = {"train": [], "inference": []}
    for metric_type in ["train", "inference"]:
        for metric_config in config.metrics.get(metric_type, []):
            # use text_encoder in metrics
            metrics[metric_type].append(
                instantiate(metric_config, text_encoder=text_encoder)
            )

    # build optimizer, learning rate scheduler
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = instantiate(config.optimizer, params=trainable_params)
    total_steps = config.trainer.n_epochs * len(dataloaders["train"])
    scheduler_args = {}
    if config.lr_scheduler._target_ == "src.utils.lr_scheduler.get_warmup_cosine_scheduler":
        scheduler_args["total_steps"] = total_steps
    lr_scheduler = instantiate(
        config.lr_scheduler, optimizer=optimizer, **scheduler_args
    )

    # epoch_len = number of iterations for iteration-based training
    # epoch_len = None or len(dataloader) for epoch-based training
    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        text_encoder=text_encoder,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


def train_vocoder(config):
    set_random_seed(config.trainer.seed)
    logger = setup_saving_and_logging(config)
    project_config = OmegaConf.to_container(config, resolve=True)
    writer = instantiate(config.writer, logger, project_config)

    device = config.trainer.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataset = instantiate(config.datasets.train)
    validation_dataset = instantiate(config.datasets.val)
    validation_steps = config.trainer.validation_steps
    if validation_steps is not None:
        indices = range(min(validation_steps, len(validation_dataset)))
        validation_dataset = Subset(validation_dataset, indices)

    dataloaders = {
        "train": instantiate(config.dataloader, dataset=train_dataset, shuffle=True),
        "val": instantiate(
            config.dataloader, dataset=validation_dataset, batch_size=1, shuffle=False
        ),
    }

    generator = instantiate(config.model.generator).to(device)
    discriminator = instantiate(config.model.discriminator).to(device)
    loss_function = instantiate(config.loss_function).to(device)

    generator_optimizer = instantiate(
        config.optimizer, params=generator.parameters(), _convert_="all"
    )
    discriminator_optimizer = instantiate(
        config.optimizer, params=discriminator.parameters(), _convert_="all"
    )
    generator_scheduler = instantiate(config.lr_scheduler, optimizer=generator_optimizer)
    discriminator_scheduler = instantiate(
        config.lr_scheduler, optimizer=discriminator_optimizer
    )

    metrics = {"train": [], "inference": []}
    for metric_config in config.get("metrics", {}).get("inference", []):
        metric = instantiate(
            metric_config, device=device, sample_rate=config.audio.config.sr
        )
        metrics["inference"].append(metric)

    trainer = VocoderTrainer(
        model=generator,
        discriminator=discriminator,
        criterion=loss_function,
        metrics=metrics,
        optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        lr_scheduler=generator_scheduler,
        discriminator_scheduler=discriminator_scheduler,
        text_encoder=None,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=config.trainer.epoch_len,
        logger=logger,
        writer=writer,
        skip_oom=False,
    )
    trainer.train()


if __name__ == "__main__":
    main()
