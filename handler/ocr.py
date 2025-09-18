import json
import base64
import io
import numpy as np
import tornado.web
import cv2

class OcrHandler(tornado.web.RequestHandler):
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

            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                raise tornado.web.HTTPError(400, 'Invalid image data')

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY_INV, 31, 15)
            contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            lines = []
            for cnt in contours[:10]:
                x, y, w, h = cv2.boundingRect(cnt)
                if w * h < 100:  # filter noise
                    continue
                lines.append({
                    'content': 'demo_text',
                    'confidence': 0.8,
                    'bbox': [int(x), int(y), int(x + w), int(y + h)]
                })

            result = {
                'mode': mode,
                'lines': sorted(lines, key=lambda l: (l['bbox'][1], l['bbox'][0]))[:20],
                'total_lines': len(lines)
            }

            self.set_header('Content-Type', 'application/json; charset=utf-8')
            self.write(json.dumps({'status': 'success', 'result': result}, ensure_ascii=False))
        except Exception as e:
            self.set_status(500)
            self.write({'status': 'error', 'message': str(e)})
