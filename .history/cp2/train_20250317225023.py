import os
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel
from torch import optim
from torch.optim.lr_scheduler import OneCycleLR
from loguru import logger
from dataset import CIFAR10_4x
from model import Net

# 配置基本路径为指定目录
BASE_DIR = "/pasteur2/u/yuhuiz/yiming/deep_learning/cp2"
# 配置 loguru 日志
log_path = os.path.join(BASE_DIR, "training_logs")
if not os.path.exists(log_path):
    os.makedirs(log_path)

# 移除默认的处理器
logger.remove()
# 添加日志文件处理器（保留到文件中）
logger.add(
    f"{log_path}/training_{time.strftime('%Y%m%d_%H%M%S')}.log",
    rotation="100 MB",  # 当文件达到100MB时轮换
    level="INFO",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{function}</cyan> - <level>{message}</level>"
)
# 添加控制台处理器（同时输出到控制台）
logger.add(
    lambda msg: print(msg, end=""),
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{function}</cyan> - <level>{message}</level>"
)

logger.info("=== 初始化训练脚本 ===")

# 自定义模型保存路径
MODEL_SAVE_DIR = '/pasteur2/u/yuhuiz/yiming/deep_learning/cp2/models'
if not os.path.exists(MODEL_SAVE_DIR):
    os.makedirs(MODEL_SAVE_DIR)
    logger.info(f"创建模型保存目录: {MODEL_SAVE_DIR}")

# 初始化用于绘图的列表
train_losses = []
train_accs = []
valid_losses = []
valid_accs = []
best_acc = 0  # 初始化最佳精度
start_epoch = 0  # 初始化起始epoch

# 配置要使用的GPU
gpu_list = list(range(2))  # 使用前2个GPU
device_ids = gpu_list
device = torch.device(f"cuda:{gpu_list[0]}" if torch.cuda.is_available() else "cpu")
logger.info(f"使用设备: {device}, GPU列表: {gpu_list}")

def format_time(seconds):
    """格式化时间为时分秒"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"

# 标签平滑损失函数
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=10, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.classes = classes
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))

def train(epoch):
    logger.info(f"开始训练 Epoch: {epoch}")
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    batch_time = time.time()
    
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        # 对于OneCycleLR，在每个batch后调用scheduler.step()
        scheduler.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # 每50个批次或在最后一个批次打印进度
        if (batch_idx + 1) % 50 == 0 or batch_idx + 1 == len(trainloader):
            elapsed = time.time() - batch_time
            logger.info(f'Epoch: [{epoch}][{batch_idx+1}/{len(trainloader)}] | '
                      f'Time: {format_time(elapsed)} | '
                      f'Loss: {train_loss/(batch_idx+1):.3f} | '
                      f'Acc: {100.*correct/total:.2f}% ({correct}/{total})')
    
    # 计算每个epoch的平均损失和准确率
    epoch_loss = train_loss / len(trainloader)
    epoch_acc = 100. * correct / total
    
    logger.success(f'训练 Epoch: {epoch} 完成 | Loss: {epoch_loss:.3f} | Acc: {epoch_acc:.2f}%')
    
    # 保存训练指标用于绘图
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    
    return epoch_loss, epoch_acc

def validate(epoch):
    global best_acc
    logger.info(f"开始验证 Epoch: {epoch}")
    net.eval()
    valid_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(validloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            
            valid_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # 每20个批次或在最后一个批次打印进度
            if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == len(validloader):
                logger.info(f'验证 Batch: [{batch_idx+1}/{len(validloader)}] | '
                          f'Loss: {valid_loss/(batch_idx+1):.3f} | '
                          f'Acc: {100.*correct/total:.2f}% ({correct}/{total})')
    
    # 计算每个epoch的平均损失和准确率
    epoch_loss = valid_loss / len(validloader)
    epoch_acc = 100. * correct / total
    
    logger.success(f'验证结果: Loss: {epoch_loss:.3f} | Acc: {epoch_acc:.2f}% ({correct}/{total})')
    
    # 保存验证指标用于绘图
    valid_losses.append(epoch_loss)
    valid_accs.append(epoch_acc)
    
    # 保存checkpoint和最佳模型
    acc = epoch_acc
    if acc > best_acc:
        logger.success('新的最佳精度! 保存模型...')
        # 保存checkpoint
        state = {
            'net': net.module.state_dict() if isinstance(net, DataParallel) else net.state_dict(),
            'acc': acc,
            'epoch': epoch,
        }
        checkpoint_dir = os.path.join(BASE_DIR, 'checkpoint')
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        torch.save(state, os.path.join(checkpoint_dir, 'ckpt.pth'))
        
        # 同时保存最佳模型到指定路径
        best_model_path = os.path.join(MODEL_SAVE_DIR, 'cifar10_4x_best.pth')
        torch.save(net.module if isinstance(net, DataParallel) else net, best_model_path)
        best_acc = acc
        logger.success(f'最佳模型已保存到 {best_model_path}')
    
    return epoch_loss, epoch_acc

def plot_metrics():
    """绘制训练和验证的损失与准确率曲线"""
    logger.info("正在绘制训练指标...")
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # 绘制损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.plot(epochs, valid_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Training Accuracy')
    plt.plot(epochs, valid_accs, 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plots_dir = os.path.join(BASE_DIR, "plots")
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    plot_path = os.path.join(plots_dir, f"training_metrics_{time.strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(plot_path)
    logger.success(f'训练指标图已保存到 {plot_path}')
    
    # 同时保存训练数据为CSV文件以便后续分析
    metrics_data = {
        'epoch': list(epochs),
        'train_loss': train_losses,
        'train_acc': train_accs,
        'valid_loss': valid_losses,
        'valid_acc': valid_accs
    }
    try:
        import pandas as pd
        df = pd.DataFrame(metrics_data)
        csv_path = os.path.join(plots_dir, f"training_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        df.to_csv(csv_path, index=False)
        logger.success(f'训练指标数据已保存到 {csv_path}')
    except ImportError:
        logger.warning("无法导入pandas，跳过CSV数据保存")

logger.info("开始准备数据...")
# 数据准备
data_root_dir = "/pasteur2/u/yuhuiz/yiming/deep_learning/cp2"
from torchvision import transforms

# 增强数据增强
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 增强色彩变化
    transforms.ToTensor(),
    transforms.Normalize([125/255, 124/255, 115/255], [60/255, 59/255, 64/255]),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33)),  # 添加随机擦除
])

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([125/255, 124/255, 115/255], [60/255, 59/255, 64/255]),
])

logger.info("加载数据集...")
# 数据集和数据加载器
trainset = CIFAR10_4x(root=data_root_dir, split="train", transform=train_transform)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=2048, shuffle=True, num_workers=8, pin_memory=True
)
validset = CIFAR10_4x(root=data_root_dir, split="valid", transform=transform)
validloader = torch.utils.data.DataLoader(
    validset, batch_size=2048, shuffle=False, num_workers=8
)

logger.info("初始化模型...")
# 创建模型
model = Net()

# 将模型包装到DataParallel中，使用指定的GPU
net = DataParallel(model, device_ids=device_ids).to(device)

logger.info(f"使用 GPUs: {device_ids}")
trainable_params = sum([param.nelement() for param in net.parameters() if param.requires_grad])
total_params = sum([param.nelement() for param in net.parameters()])
logger.info(f"可训练参数数量: {trainable_params:,}")
logger.info(f"总参数数量: {total_params:,}")

# 使用标签平滑损失函数替代原有的交叉熵损失
criterion = LabelSmoothingLoss(classes=10, smoothing=0.1)

optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-3)

# 计算所需的总步数用于OneCycleLR
steps_per_epoch = len(trainloader)
total_steps = steps_per_epoch * 3000  # 假设训练500轮

# 创建OneCycleLR学习率调度器
scheduler = OneCycleLR(
    optimizer,
    max_lr=0.1,  # 最大学习率
    total_steps=total_steps,
    pct_start=0.15,  # 学习率预热阶段占总步数的10%
    div_factor=10,  # 初始学习率 = max_lr/div_factor
    final_div_factor=40,  # 最终学习率 = max_lr/(div_factor*final_div_factor)
    anneal_strategy='cos'  # 余弦退火策略
)

# 添加断点恢复功能
checkpoint_file = os.path.join(BASE_DIR, 'checkpoint', 'ckpt.pth')
if os.path.isfile(checkpoint_file):
    try:
        logger.info(f"尝试从检查点恢复: {checkpoint_file}")
        checkpoint = torch.load(checkpoint_file)
        if isinstance(net, DataParallel):
            net.module.load_state_dict(checkpoint['net'])
        else:
            net.load_state_dict(checkpoint['net'])
        best_acc = checkpoint['acc']
        start_epoch = checkpoint['epoch'] + 1
        logger.success(f"成功从检查点恢复! 上次精度: {best_acc:.2f}%, 开始 Epoch: {start_epoch}")
        
        # 加载先前的训练记录（如果有）
        metrics_file = os.path.join(BASE_DIR, "plots", "training_metrics_latest.csv")
        if os.path.isfile(metrics_file):
            try:
                import pandas as pd
                df = pd.read_csv(metrics_file)
                train_losses = df['train_loss'].tolist()
                train_accs = df['train_acc'].tolist()
                valid_losses = df['valid_loss'].tolist()
                valid_accs = df['valid_acc'].tolist()
                logger.success("成功加载先前的训练指标记录")
                
                # 对于OneCycleLR，如果从断点恢复，需要模拟之前的步数
                # 计算之前已经走过的步数
                steps_done = start_epoch * steps_per_epoch
                for _ in range(steps_done):
                    scheduler.step()
                logger.info(f"OneCycleLR已模拟了之前的 {steps_done} 步")
            except:
                logger.warning("无法加载先前的训练指标记录，将重新开始记录")
    except:
        logger.error("加载检查点失败，将从头开始训练")

# 记录训练开始时间
start_time = time.time()
logger.info("=== 开始训练过程 ===")

try:
    # 主训练循环
    for epoch in range(start_epoch, start_epoch+3000):
        epoch_start = time.time()
        
        train_loss, train_acc = train(epoch)
        valid_loss, valid_acc = validate(epoch)
        
        # 注意：不要在这里调用scheduler.step()，因为我们在每个batch后已经调用了
        
        # 显示当前学习率和epoch耗时
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - epoch_start
        logger.info(f'Epoch {epoch} 完成，耗时 {format_time(epoch_time)}')
        logger.info(f'当前学习率: {current_lr}')
        logger.info(f'目前最佳精度: {best_acc:.2f}%')
        
        # 每N个epoch保存一次进度图
        if (epoch + 1) % 100 == 0:
            plot_metrics()
            
            # 保存最新的指标数据为latest
            try:
                import pandas as pd
                metrics_data = {
                    'epoch': list(range(1, len(train_losses) + 1)),
                    'train_loss': train_losses,
                    'train_acc': train_accs,
                    'valid_loss': valid_losses,
                    'valid_acc': valid_accs
                }
                df = pd.DataFrame(metrics_data)
                latest_csv = os.path.join(BASE_DIR, "plots", "training_metrics_latest.csv")
                df.to_csv(latest_csv, index=False)
            except:
                pass
        
        logger.info('-' * 40)  # 添加分隔线

except KeyboardInterrupt:
    logger.warning("训练被用户中断!")
    # 保存中断时的模型
    interrupted_model_path = os.path.join(MODEL_SAVE_DIR, f'cifar10_4x_interrupted_epoch_{epoch}.pth')
    torch.save(net.module if isinstance(net, DataParallel) else net, interrupted_model_path)
    logger.info(f"中断时的模型已保存到 {interrupted_model_path}")
except Exception as e:
    logger.error(f"训练过程发生错误: {str(e)}")
finally:
    # 训练总耗时
    total_time = time.time() - start_time
    logger.info(f'训练总耗时: {format_time(total_time)}')
    
    # 训练结束后绘制指标图
    if len(train_losses) > 0:
        plot_metrics()
    
    logger.success(f'最佳精度: {best_acc:.2f}%')
    logger.success(f'最佳模型保存路径: {os.path.join(MODEL_SAVE_DIR, "cifar10_4x_best.pth")}')
    logger.info("=== 训练过程结束 ===")