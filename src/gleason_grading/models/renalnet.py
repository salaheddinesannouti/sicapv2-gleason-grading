import torch.nn as nn
import torch

class SqueezeAndExcite(nn.Module):
    def __init__(self, channels, reduction_ratio):
        super().__init__()
        self.channels = channels
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            # Use / instead // to get an integer, rather than a float
            nn.Linear(channels, channels//reduction_ratio),
            nn.ReLU(),
            nn.Linear(channels//reduction_ratio, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_summary = self.squeeze(x)
        # Reshape to [batch_size, channel_summary]
        channel_summary = channel_summary.view(x.size(0), -1)
        channel_weights = self.excitation(channel_summary)
        # Reshape to [batch_size, channel_summary, height, width]
        channel_weights = channel_weights.view(x.size(0), self.channels, 1, 1)
        expanded = channel_weights * x
        return expanded


class MCRT_submodule(nn.Module):
    def __init__(self, channels, reduction_ratio):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            SqueezeAndExcite(channels, reduction_ratio)
        )
        
    def forward(self, x):
        return self.net(x)


class MCRT(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path1 = MCRT_submodule(channels, 8)
        self.path2 = MCRT_submodule(channels, 4)
        self.path3 = MCRT_submodule(channels, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        path1_out = self.path1(x)
        path2_out = self.path2(x)
        path3_out = self.path3(x)
        output = x + path1_out + path2_out + path3_out
        output = self.relu(output)
        return output


class PointWiseConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 1x1 conv. downsamples by skipping spatial positions.
        self.pointconv = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                   stride=stride, padding=0)

    def forward(self, x):
        return self.pointconv(x)


import torch.nn.functional as F


class DepthWiseConvolution(nn.Module):
    def __init__(self, in_channels, dilation, stride=1):
        super().__init__()
        self.stride = stride

        # With a 3×3 kernel and stride 1, padding by the dilation
        # keeps the height and width unchanged.
        padding = dilation if stride == 1 else 0

        self.depthconv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=padding,
            groups=in_channels,
            dilation=dilation,
        )

    def forward(self, x):
        # For GCDL's stride-2 branch, Keras SAME padding adds one
        # pixel on the right and bottom of the 192×192 feature map.
        # F.pad takes (left, right, top, bottom).
        if self.stride == 2:
            x = F.pad(x, (0, 1, 0, 1))

        # The stride-4 branch takes a 384×384 feature map and
        # reaches 96×96 with zero padding.
        return self.depthconv(x)

class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1, stride=1):
        super().__init__()
        # Stride goes on the depthwise (spatial) stage; pointwise stays stride=1
        # so it only mixes channels at the already-downsampled resolution.
        self.net = nn.Sequential(
            DepthWiseConvolution(in_channels, dilation, stride=stride),
            PointWiseConvolution(in_channels, out_channels, stride=1)
        )

    def forward(self, x):
        return self.net(x)


class GCDL(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SeparableConv(16, 16, stride=4)
        self.conv2 = SeparableConv(32, 32, stride=2)
        self.conv3 = SeparableConv(64, 64, stride=1)
        self.merge_conv = SeparableConv(112, 64, stride=1)
        self.merge_bn = nn.BatchNorm2d(64)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU()
        self.pointconv = PointWiseConvolution(64, 64)
        self.pointconv2 = PointWiseConvolution(64, 128)
        self.depthconv1 = DepthWiseConvolution(64, dilation=1)
        self.depthconv2 = DepthWiseConvolution(64, dilation=2)
        self.depthconv3 = DepthWiseConvolution(64, dilation=4)
        self.depthconv4 = DepthWiseConvolution(64, dilation=6)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
    def forward(self, x1, x2, x3):
        out1 = self.conv1(x1)
        out1 = self.relu(out1)

        out2 = self.conv2(x2)
        out2 = self.relu(out2)

        out3 = self.conv3(x3)
        out3 = self.relu(out3)

        # Align the three feature maps before concatenating.
        concat = torch.cat((out1, out2, out3), dim=1)

        # Use the merged features to weight the channels of x3.
        out4 = self.merge_conv(concat)
        out4 = self.relu(self.merge_bn(out4))
        global_pool = self.gap(out4)
        xAM = global_pool * x3

        feature_mag = self.pointconv(xAM)
        feature_mag = self.relu(feature_mag)
        feature_mag_pooled = self.pool(feature_mag)

        # Activate each dilated branch before summing.
        conv1 = self.relu(self.depthconv1(feature_mag_pooled))
        conv2 = self.relu(self.depthconv2(feature_mag_pooled))
        conv3 = self.relu(self.depthconv3(feature_mag_pooled))
        conv4 = self.relu(self.depthconv4(feature_mag_pooled))
        addition = conv1 + conv2 + conv3 + conv4

        final_output = self.pointconv2(addition)
        final_output = self.relu(final_output)
        return final_output

class ClassifierNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=7, padding=3)
        self.batch_norm1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.batch_norm3 = nn.BatchNorm2d(64)

        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.mcrt_1 = MCRT(16)
        self.mcrt_2 = MCRT(32)
        self.mcrt_3 = MCRT(64)
        self.relu = nn.ReLU()
        self.gcdl = GCDL()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        # First convolution layers 
        x1 = self.conv1(x)
        x1 = self.relu(self.batch_norm1(x1))
        x1_pooled = self.pool(x1)
        x2 = self.conv2(x1_pooled)
        x2 = self.relu(self.batch_norm2(x2))
        x2_pooled = self.pool(x2)
        x3 = self.conv3(x2_pooled)
        x3 = self.relu(self.batch_norm3(x3))
        # First MCRT block
        X1 = self.mcrt_1(x1)
        # Second MCRT block
        X2 = self.mcrt_2(x2)
        # Third MCRT block
        X3 = self.mcrt_3(x3)
        output = self.gcdl(X1, X2, X3)
        pooled = self.gap(output)
        pooled = pooled.view(pooled.size(0), -1)
        final_output = self.classifier(pooled)
        return final_output