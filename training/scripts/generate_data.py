#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成训练数据脚本
创建合成的手写文字图片用于训练
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import string
import argparse

def generate_text_image(text, width=128, height=32, font_size=20):
    """生成包含文字的图片"""
    # 创建白色背景
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    
    # 尝试使用系统字体
    try:
        # macOS系统字体
        font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
    except:
        try:
            # 备用字体
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except:
            # 使用默认字体
            font = ImageFont.load_default()
    
    # 计算文字位置（居中）
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    
    # 添加一些随机性
    x += random.randint(-5, 5)
    y += random.randint(-3, 3)
    
    # 绘制文字
    draw.text((x, y), text, fill='black', font=font)
    
    # 转换为numpy数组
    img_array = np.array(img)
    
    # 添加一些噪声和变换
    img_array = add_noise_and_transform(img_array)
    
    return img_array

def add_noise_and_transform(img):
    """添加噪声和变换"""
    # 添加高斯噪声
    noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    # 随机旋转
    angle = random.uniform(-2, 2)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    img = cv2.warpAffine(img, rotation_matrix, (w, h), borderValue=255)
    
    # 随机缩放
    scale = random.uniform(0.9, 1.1)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img = cv2.resize(img, (new_w, new_h))
    
    # 调整回原始尺寸
    if new_w != w or new_h != h:
        img = cv2.resize(img, (w, h))
    
    return img

def generate_random_text(length=None):
    """生成随机文字"""
    if length is None:
        length = random.randint(3, 10)
    
    # 生成包含数字和字母的文字
    chars = string.ascii_letters + string.digits
    text = ''.join(random.choices(chars, k=length))
    
    return text

def main():
    parser = argparse.ArgumentParser(description='Generate training data')
    parser.add_argument('--output_dir', default='training/data', help='Output directory')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of samples to generate')
    parser.add_argument('--width', type=int, default=128, help='Image width')
    parser.add_argument('--height', type=int, default=32, help='Image height')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 生成标签文件
    labels_file = os.path.join(args.output_dir, 'labels.txt')
    
    print(f"Generating {args.num_samples} samples...")
    
    with open(labels_file, 'w', encoding='utf-8') as f:
        for i in range(args.num_samples):
            # 生成随机文字
            text = generate_random_text()
            
            # 生成图片
            img_array = generate_text_image(text, args.width, args.height)
            
            # 保存图片
            img_filename = f"sample_{i:06d}.jpg"
            img_path = os.path.join(args.output_dir, img_filename)
            cv2.imwrite(img_path, img_array)
            
            # 写入标签
            f.write(f"{img_filename}\t{text}\n")
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{args.num_samples} samples")
    
    print(f"Data generation completed!")
    print(f"Images saved to: {args.output_dir}")
    print(f"Labels saved to: {labels_file}")

if __name__ == '__main__':
    main()
