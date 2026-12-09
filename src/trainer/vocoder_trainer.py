import torch
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf
from torch.nn.utils import clip_grad_norm_

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class VocoderTrainer(BaseTrainer):
    def __init__(self, discriminator, discriminator_optimizer, discriminator_scheduler, **kwargs):
        self.discriminator = discriminator
        self.discriminator_optimizer = discriminator_optimizer
        self.discriminator_scheduler = discriminator_scheduler
        self.step = 0
        self.completed_epoch = -1

        super().__init__(**kwargs)
        metric_names = ["mel_loss"]
        for metric in self.metrics["inference"]:
            metric_names.append(metric.name)
        self.evaluation_metrics = MetricTracker(*metric_names, writer=self.writer)

    def process_batch(self, batch, metrics: MetricTracker, calculate_metrics=True):
        batch = self.move_batch_to_device(batch)

        audio = batch["audio"]
        mel = batch["mel"]
        generated_audio = self.model(mel)[..., : audio.shape[-1]]
        batch["generated_audio"] = generated_audio

        if self.is_train:
            self.discriminator_optimizer.zero_grad(set_to_none=True)
            real_scores, _ = self.discriminator(audio)
            generated_scores, _ = self.discriminator(generated_audio.detach())
            discriminator_loss = self.criterion.discriminator_loss(
                real_scores, generated_scores
            )
            discriminator_loss.backward()
            discriminator_max_norm = self.cfg_trainer.get("discriminator_max_grad_norm")
            if discriminator_max_norm is not None:
                clip_grad_norm_(self.discriminator.parameters(), discriminator_max_norm)
            self.discriminator_optimizer.step()

            self.optimizer.zero_grad(set_to_none=True)
            self.discriminator.requires_grad_(False)
            try:
                with torch.no_grad():
                    _, real_features = self.discriminator(audio)
                generated_scores, generated_features = self.discriminator(
                    generated_audio
                )
                losses = self.criterion(
                    generated_audio,
                    mel,
                    generated_scores,
                    real_features,
                    generated_features,
                )
                losses["generator_loss"].backward()
                generator_max_norm = self.cfg_trainer.get("generator_max_grad_norm")
                if generator_max_norm is not None:
                    clip_grad_norm_(self.model.parameters(), generator_max_norm)
                self.optimizer.step()
            finally:
                self.discriminator.requires_grad_(True)

            losses["discriminator_loss"] = discriminator_loss
            batch["loss"] = losses["generator_loss"]
            batch["learning_rate"] = self.optimizer.param_groups[0]["lr"]
            batch["discriminator_lr"] = self.discriminator_optimizer.param_groups[0][
                "lr"
            ]
            loss_names = self.config.writer.loss_names
            self.step += 1
        else:
            mel_loss = self.criterion.mel_loss(generated_audio, mel)
            losses = {"mel_loss": mel_loss}
            loss_names = ("mel_loss",)

        batch.update(losses)

        batch_size = audio.shape[0]
        for loss_name in loss_names:
            metrics.update(loss_name, batch[loss_name].item(), n=batch_size)
        if not self.is_train:
            for metric in self.metrics["inference"]:
                metrics.update(metric.name, metric(**batch), n=batch_size)
        return batch

    def _train_epoch(self, epoch):
        self.discriminator.train()
        logs = super()._train_epoch(epoch)
        self.discriminator_scheduler.step()
        self.completed_epoch = epoch
        return logs

    def _save_checkpoint(self, epoch, save_best=False, only_best=False):
        if epoch != self.completed_epoch:
            self.logger.info("Keeping the last completed epoch checkpoint.")
            return

        generator = self.model.state_dict()
        config = OmegaConf.to_container(self.config, resolve=True)
        if not only_best or epoch % self.save_period == 0:
            checkpoint = {
                "epoch": epoch,
                "step": self.step,
                "best_mel_loss": float(self.mnt_best),
                "generator": generator,
                "discriminator": self.discriminator.state_dict(),
                "optimizers": {
                    "generator": self.optimizer.state_dict(),
                    "discriminator": self.discriminator_optimizer.state_dict(),
                },
                "schedulers": {
                    "generator": self.lr_scheduler.state_dict(),
                    "discriminator": self.discriminator_scheduler.state_dict(),
                },
                "config": config,
            }
            self._write_checkpoint(f"checkpoint-epoch{epoch}.pth", checkpoint)

        if save_best:
            self._write_checkpoint(
                "model_best.pth", {"generator": generator, "config": config}
            )

    def _load_model_weights(self, checkpoint):
        generator_state = checkpoint["generator"]
        for key in tuple(generator_state):
            if key.startswith("residual_blocks."):
                new_key = key.replace("residual_blocks.", "resid_blocks.", 1)
                generator_state[new_key] = generator_state.pop(key)

        self.model.load_state_dict(generator_state)
        self.discriminator.load_state_dict(checkpoint["discriminator"])

    def _from_pretrained(self, path):
        path = to_absolute_path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self._load_model_weights(checkpoint)
        self.logger.info("Initialized generator and discriminator from %s", path)

    def _resume_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._load_model_weights(checkpoint)
        self.optimizer.load_state_dict(checkpoint["optimizers"]["generator"])
        self.discriminator_optimizer.load_state_dict(checkpoint["optimizers"]["discriminator"])

        self.lr_scheduler.load_state_dict(checkpoint["schedulers"]["generator"])
        self.discriminator_scheduler.load_state_dict(checkpoint["schedulers"]["discriminator"])
        self.completed_epoch = checkpoint["epoch"]
        self.start_epoch = self.completed_epoch + 1
        self.step = checkpoint["step"]
        self.mnt_best = checkpoint["best_mel_loss"]
        self.logger.info("Resumed from %s at step %d", path, self.step)

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode == "train":
            self.writer.add_scalar("discriminator_lr", batch["discriminator_lr"])
        else:
            self.log_audio(**batch)

    @torch.no_grad()
    def log_audio(self, audio, generated_audio, utterance_id, **batch):
        sample_rate = self.criterion.mel_transform.config.sr
        self.writer.add_audio(f"{utterance_id[0]}_original", audio[0, 0], sample_rate)
        self.writer.add_audio(f"{utterance_id[0]}_generated", generated_audio[0, 0], sample_rate)
