import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 当in_channels不等于out_channels或stride不为1时，需要一个shortcut来改变维度
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        # 在__init__中进行初始化
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.constant_(self.bn2.weight, 1.0)
        nn.init.constant_(self.bn2.bias, 0.0)

        # 如果有shortcut层，也需要初始化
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


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 96, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(96)

        # 残差块组 1 (96 -> 96)
        self.layer1 = nn.Sequential(ResidualBlock(96, 96), ResidualBlock(96, 96))

        # 残差块组 2 (96 -> 192)
        self.layer2 = nn.Sequential(
            ResidualBlock(96, 192, stride=2), ResidualBlock(192, 192)
        )

        # 残差块组 3 (192 -> 384)
        self.layer3 = nn.Sequential(
            ResidualBlock(192, 384, stride=2), ResidualBlock(384, 384)
        )

        # 残差块组 4 (384 -> 512)
        self.layer4 = nn.Sequential(
            ResidualBlock(384, 512, stride=2), ResidualBlock(512, 512)
        )

        # 分类器
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 10)

        # 初始化第一层
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)

        # 初始化全连接层
        nn.init.kaiming_normal_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, x):
        x = self.pre_process(x)

        # 初始层
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # 残差块组
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 全局平均池化
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)

        # 分类层
        x = self.fc(x)

        return x

    def pre_process(self, x):
        return x.float()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
