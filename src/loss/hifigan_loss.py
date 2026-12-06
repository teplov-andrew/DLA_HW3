from torch import nn
from torch.nn import functional as F


class HiFiGANLoss(nn.Module):
    def __init__(self, mel_transform, mel_weight, feature_matching_weight):
        super().__init__()
        self.mel_transform = mel_transform
        self.mel_weight = mel_weight
        self.feature_matching_weight = feature_matching_weight

    def discriminator_loss(self, real_scores, generated_scores):
        loss = real_scores[0].new_zeros(())
        for real, generated in zip(real_scores, generated_scores):
            loss = loss + (real - 1).square().mean() + generated.square().mean()

        return loss

    def mel_loss(self, generated_audio, target_mel):
        generated_mel = self.mel_transform(generated_audio.squeeze(1))
        return F.l1_loss(generated_mel, target_mel)

    def forward(self, generated_audio, target_mel, generated_scores, real_features, generated_features):
        adversarial_loss = generated_audio.new_zeros(())
        feature_matching_loss = generated_audio.new_zeros(())

        for score in generated_scores:
            adversarial_loss = adversarial_loss + (score - 1).square().mean()

        for real, generated in zip(real_features, generated_features):
            for real_map, generated_map in zip(real, generated):
                feature_matching_loss = feature_matching_loss + F.l1_loss(generated_map, real_map)

        mel_loss = self.mel_loss(generated_audio, target_mel)
        generator_loss = (adversarial_loss + self.feature_matching_weight * feature_matching_loss + self.mel_weight * mel_loss)

        res = {
            "generator_loss": generator_loss,
            "adversarial_loss": adversarial_loss,
            "feature_matching_loss": feature_matching_loss,
            "mel_loss": mel_loss,
        }

        return res