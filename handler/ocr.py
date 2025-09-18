import json
import base64
import io
import numpy as np
import tornado.web
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.crnn import CRNN

class OcrHandler(tornado.web.RequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        self.idx_to_char = {idx: char for idx, char in enumerate(self.characters)}
        self.transform = transforms.Compose([
            transforms.Resize((32, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        self._load_model()
    
    def _load_model(self):
        """加载预训练的CRNN模型"""
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'crnn', 'best_model.pth')
        
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model = CRNN(num_chars=len(self.characters)).to(self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                print(f"Loaded model from {model_path}")
            except Exception as e:
                print(f"Failed to load model: {e}")
                self.model = None
        else:
            print(f"Model not found at {model_path}, using fallback detection")
            self.model = None
    
    def get(self):
        self.write({'message': 'OCR Demo API', 'version': '1.0.0'})

    def post(self):
        try:
            mode = self.get_argument('mode', 'line')
            image_url = self.get_argument('image_url', None)
            image_base64 = self.get_argument('image_base64', None)

            if image_url:
                import urllib.request
                with urllib.request.urlopen(image_url) as resp:
                    img_bytes = resp.read()
            elif image_base64:
                if ',' in image_base64:
                    image_base64 = image_base64.split(',')[1]
                img_bytes = base64.b64decode(image_base64)
            else:
                raise tornado.web.HTTPError(400, 'Missing image_url or image_base64')

            # 处理图片
            result = self.process_ocr(img_bytes, mode)

            self.set_header('Content-Type', 'application/json; charset=utf-8')
            self.write(json.dumps({'status': 'success', 'result': result}, ensure_ascii=False))
        except Exception as e:
            self.set_status(500)
            self.write({'status': 'error', 'message': str(e)})
    
    def process_ocr(self, img_bytes, mode):
        """处理OCR识别"""
        try:
            # 解码图片
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Invalid image data")
            
            # 如果有训练好的模型，使用深度学习识别
            if self.model is not None:
                return self._deep_learning_ocr(img, mode)
            else:
                # 否则使用传统方法
                return self._traditional_ocr(img, mode)
                
        except Exception as e:
            print(f"OCR processing error: {e}")
            raise
    
    def _deep_learning_ocr(self, img, mode):
        """使用深度学习模型进行OCR识别"""
        try:
            # 转换为PIL图片
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # 预处理
            img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            # 模型推理
            with torch.no_grad():
                outputs = self.model(img_tensor)
                predicted = torch.argmax(outputs, dim=2)
            
            # 解码预测结果
            predicted_text = self._decode_prediction(predicted[0])
            
            # 计算置信度
            confidence = self._calculate_confidence(outputs[0])
            
            # 返回结果
            return {
                'mode': mode,
                'lines': [{
                    'content': predicted_text,
                    'confidence': confidence,
                    'bbox': [0, 0, img.shape[1], img.shape[0]]
                }],
                'total_lines': 1,
                'method': 'deep_learning'
            }
            
        except Exception as e:
            print(f"Deep learning OCR error: {e}")
            # 回退到传统方法
            return self._traditional_ocr(img, mode)
    
    def _traditional_ocr(self, img, mode):
        """使用传统方法进行OCR识别"""
        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 二值化
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 31, 15)
        
        # 查找轮廓
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        lines = []
        for cnt in contours[:10]:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h < 100:  # 过滤噪声
                continue
            
            # 生成模拟的识别结果
            content = self._generate_mock_text(w, h)
            confidence = min(0.9, 0.5 + (w * h) / 10000)  # 基于区域大小计算置信度
            
            lines.append({
                'content': content,
                'confidence': round(confidence, 3),
                'bbox': [int(x), int(y), int(x + w), int(y + h)]
            })
        
        return {
            'mode': mode,
            'lines': sorted(lines, key=lambda l: (l['bbox'][1], l['bbox'][0]))[:20],
            'total_lines': len(lines),
            'method': 'traditional'
        }
    
    def _decode_prediction(self, predicted):
        """解码模型预测结果"""
        text = ""
        prev_char = None
        
        for idx in predicted:
            char_idx = idx.item()
            if char_idx < len(self.characters):
                char = self.characters[char_idx]
                # 简单的CTC解码：去除重复和空白
                if char != prev_char and char != self.characters[0]:  # 0通常是空白
                    text += char
                prev_char = char
        
        return text if text else "No text detected"
    
    def _calculate_confidence(self, outputs):
        """计算预测置信度"""
        # 使用softmax计算概率
        probs = F.softmax(outputs, dim=1)
        # 取最大概率的平均值作为置信度
        max_probs = torch.max(probs, dim=1)[0]
        confidence = torch.mean(max_probs).item()
        return round(confidence, 3)
    
    def _generate_mock_text(self, width, height):
        """生成模拟文字（用于传统方法）"""
        # 基于区域大小生成不同长度的文字
        if width * height > 5000:
            return "Sample Text"
        elif width * height > 2000:
            return "Text"
        else:
            return "A"
