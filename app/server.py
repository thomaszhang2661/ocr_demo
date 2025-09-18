import os
import sys
import argparse
import tornado.ioloop
import tornado.web
from tornado.options import define, options

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from handler.ocr import OcrHandler
from handler.health import HealthHandler
import logging

class CORSMixin:
    def set_default_headers(self):
        self.set_header("Access-Control-Allow-Origin", "*")
        self.set_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
    def options(self, *args, **kwargs):
        self.set_status(204)
        self.finish()

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s %(message)s')

define("address", default="0.0.0.0", type=str)
define("port", default=8888, type=int)

def make_app():
    class WrappedOcr(OcrHandler, CORSMixin):
        pass
    class WrappedHealth(HealthHandler, CORSMixin):
        pass
    return tornado.web.Application([
        (r"/", tornado.web.StaticFileHandler, {"path": "../app/templates", "default_filename": "index.html"}),
        (r"/ocr/detect", WrappedOcr),
        (r"/health", WrappedHealth),
    ])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='8888')
    args = parser.parse_args()
    options.port = int(args.port)

    app = make_app()
    app.listen(options.port, address=options.address)
    print(f"Demo server on http://{options.address}:{options.port}")
    tornado.ioloop.IOLoop.current().start()
