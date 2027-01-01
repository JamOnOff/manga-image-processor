"""Self-check of the cutting logic with a fake OCR reader: python test_ocr_controller.py"""
import os
import tempfile

import numpy as np

from OCRController import OCRController


class FakeReader:
    def readtext(self, img, **kwargs):
        # el valor del primer píxel indica qué "texto" hay en la ventana
        text = {1: ("HELLO", 0.9), 2: ("MANHUADRACOH COH", 0.5), 3: ("XQ", 0.05)}.get(int(img[0, 0, 0]))
        return [([[-5, 500], [90, 500], [90, 600], [-5, 600]], *text)] if text else []


def cut(height, marks):
    controller = object.__new__(OCRController)
    controller._OCRController__reader = FakeReader()
    controller._OCRController__ignoreText = ["manhuadragoncom"]
    controller._OCRController__canvasSize = 1280
    images = []
    for mark in marks:
        img = np.zeros((height, 100, 3), np.uint8)
        img[0] = mark
        images.append([img, ""])
    with tempfile.TemporaryDirectory() as tmp:
        out, out2 = os.path.join(tmp, "out"), os.path.join(tmp, "out_no_text")
        controller.splitImage(images, out, out2)
        return sorted(os.listdir(out)), sorted(os.listdir(out2))


if __name__ == "__main__":
    for height in (2048, 3000):
        # página con diálogo, vacía, con marca de agua y con lectura dudosa
        text, noText = cut(height, [1, 0, 2, 3])
        assert text == ["0002.jpg"], text
        assert noText == ["0001.jpg", "0003.jpg", "0004.jpg", "0005.jpg", "0006.jpg"], noText
    print("OK")
