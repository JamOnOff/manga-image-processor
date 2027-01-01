"""Self-check of the cutting logic with a fake OCR reader: python test_ocr_controller.py"""
import os
import tempfile

import numpy as np

from Images import Images
from OCRController import OCRController, chooseAccelerator


def fakeReadLines(img):
    # el valor del primer píxel indica qué "texto" hay en la ventana
    text = {1: ("HELLO", 0.9), 2: ("MANHUADRACOH COH", 0.6), 3: ("XQ", 0.05)}.get(int(img[0, 0, 0]))
    if not text:
        return []
    # dos líneas del mismo globo, separadas 10 píxeles
    return [([[-5, 500], [90, 500], [90, 540], [-5, 540]], *text), ([[20, 550], [60, 550], [60, 600], [20, 600]], *text)]


def cut(height, marks):
    controller = object.__new__(OCRController)
    controller._OCRController__readLines = fakeReadLines
    controller._OCRController__ignoreText = ["manhuadragoncom"]
    controller._OCRController__minConfidence = 0.5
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

    # las páginas se unen en orden y al ancho de la mayor
    pages = object.__new__(Images)
    pages._Images__imageInfoList = [[np.full((50, 100, 3), 10, np.uint8), "a"], [np.full((50, 50, 3), 20, np.uint8), "b"]]
    (strip, _), = pages.getJoinedImage()
    assert strip.shape == (150, 100, 3) and strip[49, 0, 0] == 10 and strip[50, 0, 0] == 20

    # cada equipo usa su aceleración, y el procesador si no hay ninguna
    cpu = "CPUExecutionProvider"
    for provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
        assert chooseAccelerator([provider, cpu]) == provider
        assert chooseAccelerator([provider, cpu], cpu=True) is None
    assert chooseAccelerator(["AzureExecutionProvider", cpu]) is None
    print("OK")
