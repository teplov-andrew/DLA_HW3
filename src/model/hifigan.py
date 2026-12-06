import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class ResidBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope
        self.layers = nn.ModuleList()

        for dilation in dilations:
            dilated = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=dilation * (kernel_size - 1) // 2)
            conv = nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2)
            nn.init.normal_(dilated.weight, std=0.01)
            nn.init.normal_(conv.weight, std=0.01)

            pair = nn.ModuleList([
                weight_norm(dilated),
                weight_norm(conv)
            ])

            self.layers.append(pair)

    def forward(self, features):
        for dilated, conv in self.layers:
            resid = F.leaky_relu(features, self.negative_slope)
            resid = dilated(resid)
            resid = F.leaky_relu(resid, self.negative_slope)
            resid = conv(resid)
            features = features + resid

        return features


class HiFiGANGenerator(nn.Module):
    def __init__(self, n_mels, initial_channels, upsample_rates, upsample_kernel_sizes, resid_kernel_sizes, resid_dilations, negative_slope=0.1):
        super().__init__()
        self.negative_slope = negative_slope
        self.input_conv = weight_norm(nn.Conv1d(n_mels, initial_channels, 7, padding=3))
        self.upsamples = nn.ModuleList()
        self.resid_blocks = nn.ModuleList()

        input_channels = initial_channels
        for stride, kernel_size in zip(upsample_rates, upsample_kernel_sizes, strict=True):
            output_channels = input_channels // 2
            upsample = nn.ConvTranspose1d(input_channels, output_channels, kernel_size, stride=stride, padding=(kernel_size - stride) // 2,)
            nn.init.normal_(upsample.weight, std=0.01)
            self.upsamples.append(weight_norm(upsample))

            blocks = nn.ModuleList()
            for resid_kernel_size in resid_kernel_sizes:
                block = ResidBlock(output_channels, resid_kernel_size, resid_dilations, negative_slope)
                blocks.append(block)

            self.resid_blocks.append(blocks)
            input_channels = output_channels

        output_conv = nn.Conv1d(input_channels, 1, 7, padding=3)
        nn.init.normal_(output_conv.weight, std=0.01)
        self.output_conv = weight_norm(output_conv)

    def forward(self, mel):
        features = self.input_conv(mel)
        for upsample, blocks in zip(self.upsamples, self.resid_blocks):
            features = F.leaky_relu(features, self.negative_slope)
            features = upsample(features)
            block_outputs = []
            for block in blocks:
                block_outputs.append(block(features))
            features = sum(block_outputs)

        features = F.leaky_relu(features, self.negative_slope)
        audio = self.output_conv(features)
        return torch.tanh(audio)
