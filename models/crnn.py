#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CRNN (Convolutional Recurrent Neural Network) Model
用于文字识别的端到端深度学习模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class CRNN(nn.Module):
    """CRNN模型：CNN特征提取 + RNN序列建模 + CTC解码"""
    
    def __init__(self, img_height=32, img_width=128, num_chars=37, hidden_size=256):
        super(CRNN, self).__init__()
        
        self.img_height = img_height
        self.img_width = img_width
        self.num_chars = num_chars
        self.hidden_size = hidden_size
        
        # CNN特征提取器 (使用VGG16的backbone)
        self.cnn = self._create_cnn_backbone()
        
        # RNN序列建模
        self.rnn = nn.GRU(
            input_size=512,  # CNN输出特征维度
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        # 分类器
        self.classifier = nn.Linear(hidden_size * 2, num_chars)
        
    def _create_cnn_backbone(self):
        """创建CNN特征提取器"""
        # 使用VGG16作为backbone
        vgg = models.vgg16(pretrained=True)
        # 移除最后的分类层
        features = list(vgg.features.children())[:-1]
        
        # 添加自定义的卷积层
        features.extend([
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        ])
        
        return nn.Sequential(*features)
    
    def forward(self, x):
        """前向传播"""
        # CNN特征提取
        conv_features = self.cnn(x)  # [B, 512, H', W']
        
        # 调整维度用于RNN
        b, c, h, w = conv_features.size()
        conv_features = conv_features.view(b, c * h, w)  # [B, 512*H', W']
        conv_features = conv_features.permute(0, 2, 1)   # [B, W', 512*H']
        
        # 如果特征维度不匹配，进行线性变换
        if conv_features.size(-1) != 512:
            conv_features = F.adaptive_avg_pool1d(conv_features.transpose(1, 2), 512).transpose(1, 2)
        
        # RNN序列建模
        rnn_output, _ = self.rnn(conv_features)  # [B, W', hidden_size*2]
        
        # 分类
        output = self.classifier(rnn_output)  # [B, W', num_chars]
        
        return output
    
    def predict(self, x):
        """预测函数"""
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            # 使用argmax进行解码
            predicted = torch.argmax(output, dim=2)
            return predicted

class CRAFT(nn.Module):
    """CRAFT模型：用于文字检测"""
    
    def __init__(self, pretrained=True):
        super(CRAFT, self).__init__()
        
        # 使用VGG16作为backbone
        vgg = models.vgg16(pretrained=pretrained)
        self.backbone = vgg.features
        
        # 上采样网络
        self.upconv1 = self._make_upconv(1024, 512, 256)
        self.upconv2 = self._make_upconv(512, 256, 128)
        self.upconv3 = self._make_upconv(256, 128, 64)
        self.upconv4 = self._make_upconv(128, 64, 32)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        
    def _make_upconv(self, in_channels, mid_channels, out_channels):
        """创建上采样卷积块"""
        return nn.Sequential(
            nn.Conv2d(in_channels + mid_channels, mid_channels, kernel_size=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """前向传播"""
        # 特征提取
        features = []
        for layer in self.backbone:
            x = layer(x)
            if isinstance(layer, nn.ReLU) and x.size(1) in [64, 128, 256, 512]:
                features.append(x)
        
        # 上采样
        x = self.upconv1(torch.cat([features[-1], features[-2]], dim=1))
        x = self.upconv2(torch.cat([x, features[-3]], dim=1))
        x = self.upconv3(torch.cat([x, features[-4]], dim=1))
        x = self.upconv4(torch.cat([x, features[-5]], dim=1))
        
        # 分类
        output = self.classifier(x)
        
        return output
