# UNet 模型定义脚本
# 本文件定义了用于 KiTS19 肾脏与肿瘤分割任务的轻量级 U-Net 网络结构
# 针对医学 CT 图像的特点，网络以单通道 CT 切片作为输入
# 输出为多类别语义分割结果，分别对应背景、肾脏和肿瘤区域

import torch
from torch import nn
from torch.nn import functional as F

class Conv_Block(nn.Module):
    # 双卷积块
    def __init__(self, in_channel, out_channel, dropout_rate=0.3):
        super(Conv_Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 3, 1, 1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(dropout_rate),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel, out_channel, 3, 1, 1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(dropout_rate),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self, x):
        return self.layer(x)
    
class DownSample(nn.Module):
    # 下采样块
    def __init__(self, in_channel, out_channel, dropout_rate=0.3):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 3, 2, 1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(dropout_rate),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self, x):
        return self.layer(x)
    
class UpSample(nn.Module):
    # 上采样块
    def __init__(self, in_channel, out_channel):
        super(UpSample, self).__init__()
        self.up_conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

    def forward(self, x, skip_connection):
        x = self.up_conv(x)
        # 调整skip connection的尺寸以匹配
        if x.shape != skip_connection.shape:
            x = F.interpolate(x, size=skip_connection.shape[2:], mode='bilinear', align_corners=True)
        return torch.cat([x, skip_connection], dim=1)
    
class UNet(nn.Module):
    # U-Net 主体结构
    def __init__(self, num_classes=3, dropout_rate=0.3):
        super(UNet, self).__init__()

        # 编码器
        self.c1 = Conv_Block(1, 32, dropout_rate)
        self.d1 = DownSample(32, 64, dropout_rate)
        self.c2 = Conv_Block(64, 64, dropout_rate)
        self.d2 = DownSample(64, 128, dropout_rate)
        self.c3 = Conv_Block(128, 128, dropout_rate)
        self.d3 = DownSample(128, 256, dropout_rate)
        self.c4 = Conv_Block(256, 256, dropout_rate)
        self.d4 = DownSample(256, 512, dropout_rate)
        self.c5 = Conv_Block(512, 512, dropout_rate)

        # 解码器
        self.u1 = UpSample(512, 256)
        self.c6 = Conv_Block(512, 256, dropout_rate)
        self.u2 = UpSample(256, 128)
        self.c7 = Conv_Block(256, 128, dropout_rate)
        self.u3 = UpSample(128, 64)
        self.c8 = Conv_Block(128, 64, dropout_rate)
        self.u4 = UpSample(64, 32)
        self.c9 = Conv_Block(64, 32, dropout_rate)

        # 输出层
        self.out_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器路径
        e1 = self.c1(x)
        e2 = self.c2(self.d1(e1))
        e3 = self.c3(self.d2(e2))
        e4 = self.c4(self.d3(e3))
        b = self.c5(self.d4(e4))
        
        # 解码器路径
        d1 = self.c6(self.u1(b, e4))
        d2 = self.c7(self.u2(d1, e3))
        d3 = self.c8(self.u3(d2, e2))
        d4 = self.c9(self.u4(d3, e1))

        out = self.out_conv(d4)
        return out
    
if __name__ == "__main__":
    # 测试不同的尺寸的输入
    model = UNet(num_classes=3)

    # 测试512x512输入
    x1 = torch.randn((2, 1, 512, 512))
    y1 = model(x1)
    print(f"输入512×512形状: {x1.shape}")
    print(f"输出512×512形状: {y1.shape}")  # torch.Size([2, 1, 512, 512])

    # 测试256x256输入
    x2 = torch.randn((2, 1, 256, 256))
    y2 = model(x2)
    print(f"输入256×256形状: {x2.shape}")
    print(f"输出256×256形状: {y2.shape}") # torch.Size([2, 1, 256, 256])