import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, use_se=False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.use_se = use_se
        if use_se:
            self.se = SEModule(planes, reduction=8)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.use_se:
            out = self.se(out)

        out += self.shortcut(x)
        out = F.relu(out)
        return out

class CifarResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, width_factor=1, use_se=False):
        super(CifarResNet, self).__init__()
        self.in_planes = int(16 * width_factor)
        self.use_se = use_se

        self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)

        self.layer1 = self._make_layer(block, 16 * width_factor, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32 * width_factor, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64 * width_factor, num_blocks[2], stride=2)

        self.linear = nn.Linear(int(64 * width_factor) * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for i, stride in enumerate(strides):
            use_se = self.use_se and i % 2 == 0
            layers.append(block(self.in_planes, planes, stride, use_se=use_se))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.1)
        out = F.max_pool2d(out, kernel_size=2, stride=2)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_model_size(model):
    num_params = count_parameters(model)
    size_bytes = num_params * 4
    size_mb = size_bytes / (1024 * 1024)
    return size_mb

def Net(num_classes=10):
    model = CifarResNet(
        block=BasicBlock,
        num_blocks=[4, 4, 4],
        num_classes=num_classes,
        width_factor=3,
        use_se=True
    )

    num_params = count_parameters(model)
    model_size_mb = estimate_model_size(model)

    print(f'ResNet parameters: {num_params/1000000:.2f}M')
    print(f'ResNet model size: {model_size_mb:.2f}MB')

    return model