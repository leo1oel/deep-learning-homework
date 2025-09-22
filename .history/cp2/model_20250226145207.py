import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """基础残差块，参数更少"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 第二个卷积层
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        # 使用kaiming初始化卷积层
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        # 初始化BN层
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.constant_(self.bn2.weight, 1.0)
        nn.init.constant_(self.bn2.bias, 0.0)
        # 初始化shortcut
        if len(self.shortcut) > 0:
            nn.init.kaiming_normal_(self.shortcut[0].weight)
            nn.init.constant_(self.shortcut[1].weight, 1.0)
            nn.init.constant_(self.shortcut[1].bias, 0.0)

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = F.relu(out)

        return out


class CifarResNet(nn.Module):
    """轻量级ResNet，专为CIFAR10设计"""

    def __init__(self, num_classes=10):
        super(CifarResNet, self).__init__()

        # 减小初始通道数
        self.in_channels = 32  # 从96降到32

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)

        # 残差层组 - 减少通道数和层数
        self.layer1 = self._make_layer(32, blocks=2, stride=1)  # 32x32x32
        self.layer2 = self._make_layer(64, blocks=2, stride=2)  # 16x16x64
        self.layer3 = self._make_layer(128, blocks=2, stride=2)  # 8x8x128
        # 去掉了第四个残差层组

        # 分类器
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        # 初始化权重
        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride):
        layers = []

        # 第一个残差块可能改变维度和做下采样
        layers.append(BasicBlock(self.in_channels, out_channels, stride))

        # 更新当前通道数
        self.in_channels = out_channels

        # 添加剩余的残差块
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.kaiming_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # 确保输入是浮点型并移动到正确的设备
        if x.dtype != torch.float32:
            x = x.float()

        # 确保数据格式正确
        if x.dim() == 3:
            x = x.unsqueeze(0)  # 添加批次维度

        # 初始层
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # 残差层组
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # 全局平均池化
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)

        # 分类层
        x = self.fc(x)

        return x

    def count_parameters(self):
        """计算模型的参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# 创建模型实例
def create_model():
    return CifarResNet(num_classes=10)
