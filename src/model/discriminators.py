from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        kernel_size = (5, 1)
        padding = (2, 0)
        self.layers = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(1, 32, kernel_size, stride=(3, 1), padding=padding)
                ),
                weight_norm(
                    nn.Conv2d(32, 128, kernel_size, stride=(3, 1), padding=padding)
                ),
                weight_norm(
                    nn.Conv2d(128, 512, kernel_size, stride=(3, 1), padding=padding)
                ),
                weight_norm(
                    nn.Conv2d(512, 1024, kernel_size, stride=(3, 1), padding=padding)
                ),
                weight_norm(
                    nn.Conv2d(1024, 1024, kernel_size, stride=(1, 1), padding=padding)
                ),
            ]
        )
        self.output_conv = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, audio):
        padding = -audio.shape[-1] % self.period
        if padding:
            audio = F.pad(audio, (0, padding), mode="reflect")

        features = audio.reshape(audio.shape[0], 1, -1, self.period)
        feature_maps = []
        for layer in self.layers:
            features = F.leaky_relu(layer(features), negative_slope=0.1)
            feature_maps.append(features)

        scores = self.output_conv(features)
        feature_maps.append(scores)
        return scores.flatten(1), feature_maps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods):
        super().__init__()
        self.discriminators = nn.ModuleList()
        for period in periods:
            self.discriminators.append(PeriodDiscriminator(period))

    def forward(self, audio):
        scores = []
        feature_maps = []
        for discriminator in self.discriminators:
            period_scores, period_features = discriminator(audio)
            scores.append(period_scores)
            feature_maps.append(period_features)

        return scores, feature_maps


class ScaleDiscriminator(nn.Module):
    def __init__(self, normalize):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                normalize(nn.Conv1d(1, 128, kernel_size=15, padding=7)),
                normalize(
                    nn.Conv1d(128, 128, kernel_size=41, stride=2, padding=20, groups=4)
                ),
                normalize(
                    nn.Conv1d(128, 256, kernel_size=41, stride=2, padding=20, groups=16)
                ),
                normalize(
                    nn.Conv1d(256, 512, kernel_size=41, stride=4, padding=20, groups=16)
                ),
                normalize(
                    nn.Conv1d(
                        512, 1024, kernel_size=41, stride=4, padding=20, groups=16
                    )
                ),
                normalize(nn.Conv1d(1024, 1024, kernel_size=41, padding=20, groups=16)),
                normalize(nn.Conv1d(1024, 1024, kernel_size=5, padding=2)),
            ]
        )
        self.output_conv = normalize(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, audio):
        features = audio
        feature_maps = []
        for layer in self.layers:
            features = F.leaky_relu(layer(features), negative_slope=0.1)
            feature_maps.append(features)

        scores = self.output_conv(features)
        feature_maps.append(scores)
        return scores.flatten(1), feature_maps


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(spectral_norm),
                ScaleDiscriminator(weight_norm),
                ScaleDiscriminator(weight_norm),
            ]
        )
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=2)

    def forward(self, audio):
        half_rate = self.pool(audio)
        quarter_rate = self.pool(half_rate)
        scores = []
        feature_maps = []
        for discriminator, waveform in zip(self.discriminators, (audio, half_rate, quarter_rate)):
            scale_scores, scale_features = discriminator(waveform)
            scores.append(scale_scores)
            feature_maps.append(scale_features)

        return scores, feature_maps


class HiFiGANDiscriminator(nn.Module):
    def __init__(self, periods):
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(periods)
        self.msd = MultiScaleDiscriminator()

    def forward(self, audio):
        period_scores, period_features = self.mpd(audio)
        scale_scores, scale_features = self.msd(audio)
        return period_scores + scale_scores, period_features + scale_features
