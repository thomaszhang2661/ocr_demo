#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OCR模型训练主脚本
一键生成数据并训练模型
"""

import os
import sys
import subprocess
import argparse

def run_command(cmd, description):
    """运行命令并显示进度"""
    print(f"\n{'='*50}")
    print(f"🚀 {description}")
    print(f"{'='*50}")
    print(f"Running: {cmd}")
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print("Output:", result.stdout)
    else:
        print(f"❌ {description} failed!")
        print("Error:", result.stderr)
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Train OCR model with complete pipeline')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of training samples to generate')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--skip_data_generation', action='store_true', help='Skip data generation step')
    
    args = parser.parse_args()
    
    print("🎯 OCR Model Training Pipeline")
    print("=" * 50)
    print(f"Training samples: {args.num_samples}")
    print(f"Training epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 50)
    
    # 步骤1: 生成训练数据
    if not args.skip_data_generation:
        data_cmd = f"python training/scripts/generate_data.py --num_samples {args.num_samples}"
        if not run_command(data_cmd, "Generating training data"):
            print("❌ Data generation failed, exiting...")
            return
    
    # 步骤2: 训练模型
    train_cmd = f"python training/scripts/train_crnn.py --epochs {args.epochs} --batch_size {args.batch_size}"
    if not run_command(train_cmd, "Training CRNN model"):
        print("❌ Model training failed, exiting...")
        return
    
    print("\n🎉 Training pipeline completed successfully!")
    print("\n📁 Generated files:")
    print("  - training/data/: Training images and labels")
    print("  - models/crnn/: Trained model files")
    print("\n🚀 You can now start the OCR server:")
    print("  python app/server.py --port 8888")
    print("\n🌐 Test the API:")
    print("  curl http://localhost:8888/health")

if __name__ == '__main__':
    main()
