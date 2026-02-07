# 训练脚本主入口

import os
import sys
import torch

# 确保能导入项目模块
sys.path.append('.')

def main():
    print("="*60)
    print("KiTS19 训练开始")
    print("="*60)
    
    # 硬编码数据路径 - 需要时在云平台修改这里
    DATA_ROOT = "rawdata/kits19/data"  # 本地路径
    # DATA_ROOT = "/workspace/Data/kits19/data"  # 云平台路径
    # DATA_ROOT = "/data/kits19/data"  # 其他云平台路径
    
    # 检查数据是否存在
    if not os.path.exists(DATA_ROOT):
        print(f"❌ 错误：找不到数据集路径 {DATA_ROOT}")
        print("请修改 run.py 中的 DATA_ROOT 变量为正确的路径")
        print("可能的路径：")
        print("  本地：'rawdata/kits19/data'")
        print("  云平台：'/workspace/Data/kits19/data'")
        print("  云平台：'/data/kits19/data'")
        sys.exit(1)
    
    print(f"✅ 数据集路径: {DATA_ROOT}")
    
    # 检查GPU
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ 使用GPU: {gpu_name}")
    else:
        device = "cpu"
        print("⚠️  使用CPU（训练会很慢）")
    
    # 导入并运行训练
    from scripts.train import main as train_main
    from scripts.train import get_args
    
    # 设置参数
    import argparse
    
    class Args:
        def __init__(self):
            self.data_root = DATA_ROOT
            self.epochs = 100  # 完整训练
            self.batch_size = 32 if device == "cuda" else 2
            self.lr = 1e-4
            self.num_classes = 3
            self.save_path = "outputs"
            self.device = device
            self.num_workers = 8 if device == "cuda" else 0
    
    # 模拟命令行参数
    import sys
    sys.argv = [
        "train.py",
        "--data_root", DATA_ROOT,
        "--epochs", "100",
        "--batch_size", str(32 if device == "cuda" else 2),
        "--lr", "1e-4",
        "--save_path", "outputs",
        "--device", device
    ]
    
    # 运行
    print("\n开始训练...")
    train_main()

if __name__ == "__main__":
    main()