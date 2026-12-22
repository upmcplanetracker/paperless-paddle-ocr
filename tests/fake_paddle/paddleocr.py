"""A tiny stand-in for PaddleOCR, imported by the real OCR process in tests.

An image's height picks the behaviour, so a test can place a bad page
anywhere in a document. Every other image reads as "page text".
"""

import os
import signal
import time

RAISES, HANGS, KILLED, NOISY_EXIT = 301, 302, 303, 304


class PaddleOCR:
    def __init__(self, **kwargs):
        if kwargs.get("text_recognition_model_name") == "no_such_rec":
            raise ValueError("unknown model")

    def predict(self, image):
        height = image.shape[0]
        if height == RAISES:
            raise RuntimeError("inference failed")
        if height == HANGS:
            time.sleep(600)
        if height == KILLED:
            os.kill(os.getpid(), signal.SIGKILL)
        if height == NOISY_EXIT:
            os._exit(3)
        return [{"rec_texts": ["page text"], "rec_scores": [0.9]}]
