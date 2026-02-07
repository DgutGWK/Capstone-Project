import os
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datasets.kits19_2d import KiTS19_2D_Dataset
from models.unet import UNet
from utils.loss import DiceCELoss, dice_score

# 参数配置
def get_args():
    parser = argparse.ArgumentParser(description="KiTS19 2D U-Net Training")
    parser.add_argument("--data_root", type=str, default="rawdata/kits19/data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--save_path", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

# 单个 Epoch 的训练
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (batch_idx + 1) % 10 == 0:
            print(f"  [Batch {batch_idx + 1}/{len(loader)}] Loss: {loss.item():.4f}")

    epoch_loss = total_loss / len(loader)
    return epoch_loss

# 验证阶段
@torch.no_grad()
def validate(model, loader, device, num_classes):
    model.eval()
    dice_sum = torch.zeros(num_classes, device=device)
    count = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        outputs = model(images)
        _, dices = dice_score(outputs, masks, num_classes)
        dice_sum += torch.stack(dices)
        count += 1
    mean_dice_per_class = dice_sum / count
    mean_dice = mean_dice_per_class.mean().item()
    return mean_dice, mean_dice_per_class.cpu().numpy()

# 主训练流程
def main():
    args = get_args()
    os.makedirs(args.save_path, exist_ok=True)

    print("=" * 60)
    print(f"Training Configuration:")
    print(f"  Device: {args.device}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Validation Split: {args.val_split}")
    print("=" * 60)

    print("\nBuilding datasets...")
    train_dataset = KiTS19_2D_Dataset(
        data_root=args.data_root,
        mode="train",
        val_split=args.val_split
    )
    val_dataset = KiTS19_2D_Dataset(
        data_root=args.data_root,
        mode="val",
        val_split=args.val_split
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    print(f"Train samples:{len(train_dataset)}")
    print(f"Val samples:{len(val_dataset)}")

    print("\nBuilding model...")
    model = UNet(num_classes=args.num_classes).to(args.device)

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = DiceCELoss(
        num_classes=args.num_classes,
        class_weight=torch.tensor([0.1, 0.3, 0.6])
    )

    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, verbose=True)

    best_tumor_dice = 0.0

    print("\nStart training...")
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 40)

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            args.device
        )

        mean_dice, dices = validate(
            model,
            val_loader,
            args.device,
            args.num_classes
        )

        tumor_dice = dices[2]
        scheduler.step(tumor_dice)

        print(f"\nSummary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Mean Dice: {mean_dice:.4f}")
        print(f"  Class Dice: Background={dices[0]:.4f}, Kidney={dices[1]:.4f}, Tumor={dices[2]:.4f}")


        if tumor_dice > best_tumor_dice:
            best_tumor_dice = tumor_dice
            save_path = os.path.join(args.save_path, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"✓ Saved best model to {save_path}")

    print("\n" + "=" * 60)
    print("Training finished.")
    print(f"Best Tumor Dice: {best_tumor_dice:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()