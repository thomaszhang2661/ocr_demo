# OCR Demo Project

A clean, minimal OCR demo server built with open source technologies. This project demonstrates text detection and recognition capabilities using Tornado web framework and OpenCV image processing.

## 🚀 Features

- **Text Detection**: OpenCV-based contour detection for text regions
- **RESTful API**: Clean HTTP API for image processing
- **Web Interface**: Simple HTML interface for testing
- **Docker Support**: Containerized deployment
- **CORS Enabled**: Cross-origin request support
- **Health Monitoring**: Built-in health check endpoint

## 📡 API Endpoints

### OCR Detection
```http
POST /ocr/detect
Content-Type: application/x-www-form-urlencoded

Parameters:
- image_url: URL of image to process
- image_base64: Base64 encoded image data
- mode: Detection mode (line/essay) - optional
```

**Response:**
```json
{
  "status": "success",
  "result": {
    "mode": "line",
    "lines": [
      {
        "content": "demo_text",
        "confidence": 0.8,
        "bbox": [x1, y1, x2, y2]
      }
    ],
    "total_lines": 1
  }
}
```

### Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "ok"
}
```

## 🛠️ Technology Stack

- **Backend**: Python 3.9+, Tornado 6.5+
- **Image Processing**: OpenCV 4.12+
- **Containerization**: Docker
- **Frontend**: HTML5, JavaScript

## 🚀 Quick Start

### Local Development

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ocr-demo-project
   ```

2. **Setup virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the server**
   ```bash
   python app/server.py --port 8888
   ```

5. **Access the demo**
   - Web Interface: http://localhost:8888
   - API Endpoint: http://localhost:8888/ocr/detect
   - Health Check: http://localhost:8888/health

### Docker Deployment

1. **Build the image**
   ```bash
   docker build -t ocr-demo .
   ```

2. **Run the container**
   ```bash
   docker run -p 8888:8888 ocr-demo
   ```

## 📝 Usage Examples

### Using curl

```bash
# Health check
curl http://localhost:8888/health

# OCR detection with image URL
curl -X POST http://localhost:8888/ocr/detect \
  -d "mode=line&image_url=https://example.com/image.jpg"

# OCR detection with base64 image
curl -X POST http://localhost:8888/ocr/detect \
  -d "mode=line&image_base64=data:image/jpeg;base64,/9j/4AAQ..."
```

### Using Python requests

```python
import requests
import base64

# Read image file
with open('image.jpg', 'rb') as f:
    img_b64 = base64.b64encode(f.read()).decode()

# Send request
response = requests.post('http://localhost:8888/ocr/detect', 
                        data={'mode': 'line', 'image_base64': f'data:image/jpeg;base64,{img_b64}'})

print(response.json())
```

## 🏗️ Project Structure

```
ocr-demo-project/
├── app/
│   ├── server.py          # Main server application
│   └── templates/
│       └── index.html     # Web interface
├── handler/
│   ├── ocr.py            # OCR request handler
│   └── health.py         # Health check handler
├── requirements.txt      # Python dependencies
├── Dockerfile           # Docker configuration
├── start.sh            # Startup script
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## 🔧 Configuration

The server can be configured using command line arguments:

```bash
python app/server.py --port 8888  # Custom port
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## ⚠️ Disclaimer

This is a demonstration project built for educational and portfolio purposes. It uses simplified text detection algorithms and is not intended for production use.
