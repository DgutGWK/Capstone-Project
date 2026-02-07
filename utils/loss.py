# 损失函数与评估指标脚本
# 在训练阶段采用 Dice Loss 与 Cross-Entropy Loss 的组合损失函数，
# 以兼顾类别不平衡条件下的区域重叠优化能力与梯度稳定性。
# 在评估阶段，基于预测结果计算多类别 Dice 系数，分别衡量肾脏与肿瘤区域的分割性能

import torch
import torch.nn as nn
import torch.nn.functional as F

def convert_to_onehot(tensor, num_classes):
    """
    将标签图转换为 One-Hot 编码
    Args:
        tensor: [B, H, W]，值为 0,1,2
        num_classes: 类别数
    Returns:
        onehot: [B, C, H, W]
    """
    onehot = F.one_hot(tensor, num_classes) # [B, H, W, C]
    onehot = onehot.permute(0, 3, 1, 2) # [B, C, H, W]
    return onehot.float()

def dice_loss(pred, target, smooth=1e-5, class_weight=None):
    """
    计算加权 Dice Loss
    Args:
        pred: 预测概率图 [B, C, H, W]
        target: 真实标签图 One-Hot 编码 [B, C, H, W]
        smooth: 平滑项，防止除零
        class_weight: 类别权重，用于加权不同类别的 Dice Loss
    Returns:
        dice_loss: Dice 损失值
    """
    intersection = (pred * target).sum(dim=(0, 2, 3))
    union = pred.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    dice = (2. * intersection + smooth) / (union + smooth)
    if class_weight is not None:
        class_weight = class_weight.to(pred.device)
        weighted_dice = (class_weight * dice).sum() / class_weight.sum()
        loss = 1 - weighted_dice
    else:
        loss = 1 - dice.mean()
    return loss

class DiceCELoss(nn.Module):
    """
    Dice Loss 与 Cross-Entropy Loss 的组合损失函数
    """
    def __init__(self, num_classes, ce_weight=1.0, dice_weight=1.0, class_weight=None, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.weight_ce = ce_weight
        self.weight_dice = dice_weight
        self.class_weight = class_weight
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        """
        计算组合损失
        Args:
            logits: 预测 logits [B, C, H, W]
            targets: 真实标签图 [B, H, W]
        Returns:
            loss: 组合损失值
        """
        ce = self.ce_loss(logits, targets)
        probs = F.softmax(logits, dim=1)
        targets_onehot = convert_to_onehot(targets, self.num_classes)
        dice = dice_loss(probs, targets_onehot, self.smooth, self.class_weight)
        loss = self.weight_ce * ce + self.weight_dice * dice
        return loss
    
def dice_score(logits, target, num_classes, smooth=1e-5):
    """
    计算多类别 Dice 系数
    Args:
        logits: 预测 logits [B, C, H, W]
        target: 真实标签图 [B, H, W]
        num_classes: 类别数
        smooth: 平滑项，防止除零
    Returns:
        dice_scores: 每个类别的 Dice 系数列表
    """
    pred = torch.argmax(logits, dim=1)  # [B, H, W]

    dices = []
    for i in range(num_classes):
        pred_i = (pred == i).float()
        target_i = (target == i).float()

        intersection = (pred_i * target_i).sum()
        union = pred_i.sum() + target_i.sum()

        dice = (2. * intersection + smooth) / (union + smooth)
        dices.append(dice)

    mean_dice = torch.mean(torch.stack(dices))
    return mean_dice, dices