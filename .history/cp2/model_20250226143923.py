import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Improved Residual Block with bottleneck design and dropout"""

    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.2):
        super(ResidualBlock, self).__init__()

        # 添加瓶颈设计，先降维再升维
        self.expansion = 4
        bottleneck_channels = out_channels // self.expansion

        self.conv1 = nn.Conv2d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)

        self.conv2 = nn.Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)

        self.conv3 = nn.Conv2d(
            bottleneck_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(out_channels)

        # 添加dropout提高泛化能力
        self.dropout = nn.Dropout(dropout_rate)

        # 当in_channels不等于out_channels或stride不为1时，需要一个shortcut来改变维度
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        # 使用kaiming初始化权重
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv3.weight, mode="fan_out", nonlinearity="relu")

        # 初始化BN层
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.constant_(self.bn2.weight, 1.0)
        nn.init.constant_(self.bn2.bias, 0.0)
        nn.init.constant_(self.bn3.weight, 1.0)
        nn.init.constant_(self.bn3.bias, 0.0)

        # 如果有shortcut层，也需要初始化
        if len(self.shortcut) > 0:
            nn.init.kaiming_normal_(
                self.shortcut[0].weight, mode="fan_out", nonlinearity="relu"
            )
            nn.init.constant_(self.shortcut[1].weight, 1.0)
            nn.init.constant_(self.shortcut[1].bias, 0.0)

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = F.relu(out)

        return out


# 优化版 - 轻量级ResNet
class Net(nn.Module):
    """更轻量级的CIFAR-10 ResNet架构"""

    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(LiteNet, self).__init__()

        # 初始层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)

        # 使用原始的ResidualBlock (非瓶颈版)
        self.layer1 = nn.Sequential(
            self._make_layer(32, 64, 2, dropout_rate),
        )

        self.layer2 = nn.Sequential(
            self._make_layer(64, 128, 2, dropout_rate, stride=2),
        )

        self.layer3 = nn.Sequential(
            self._make_layer(128, 256, 2, dropout_rate, stride=2),
        )

        # 全局平均池化和分类器
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(256, num_classes)

        # 初始化
        self._init_weights()

    def _make_layer(
        self, in_channels, out_channels, num_blocks, dropout_rate, stride=1
    ):
        layers = []
        # 第一个block可能改变维度
        layers.append(
            SimpleResidualBlock(in_channels, out_channels, stride, dropout_rate)
        )

        # 其余的block不改变维度
        for _ in range(1, num_blocks):
            layers.append(
                SimpleResidualBlock(out_channels, out_channels, 1, dropout_rate)
            )

        return nn.Sequential(*layers)

    def _init_weights(self):
        # 初始层
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)

        # 初始化全连接层
        nn.init.kaiming_normal_(self.fc.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, x):
        x = self.pre_process(x)

        # 初始层
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # 残差层
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # 全局平均池化
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)

        # 分类层
        x = self.fc(x)

        return x

    def pre_process(self, x):
        return x.float()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleResidualBlock(nn.Module):
    """简化版的残差块，适合小型网络"""

    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.3):
        super(SimpleResidualBlock, self).__init__()

        # 主路径
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout_rate)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 短路连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        # 权重初始化
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")

        # BatchNorm初始化
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.constant_(self.bn2.weight, 1.0)
        nn.init.constant_(self.bn2.bias, 0.0)

        # shortcut初始化
        if len(self.shortcut) > 0:
            nn.init.kaiming_normal_(
                self.shortcut[0].weight, mode="fan_out", nonlinearity="relu"
            )
            nn.init.constant_(self.shortcut[1].weight, 1.0)
            nn.init.constant_(self.shortcut[1].bias, 0.0)

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = F.relu(out)

        return out
