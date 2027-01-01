"""Self-check of the cutting logic with a fake OCR reader: python test_ocr_controller.py"""
import os
import tempfile

import cv2
import numpy as np

from Images import Images
from OCRController import OCRController, chooseAccelerator


def fakeReadLines(img):
    # el valor del primer píxel indica qué "texto" hay en la ventana
    text = {1: ("HELLO", 0.9), 2: ("MANHUADRACOH COH", 0.9), 3: ("XQ", 0.05)}.get(int(img[0, 0, 0]))
    if img[0, 0, 0] == 4 and img.shape[0] == 2560: # texto cortado por el borde de la zona
        return [([[10, 2500], [90, 2500], [90, 2560], [10, 2560]], "HALF", 0.9)]
    if not text:
        return []
    # dos líneas del mismo globo, separadas 10 píxeles
    return [([[-5, 500], [90, 500], [90, 540], [-5, 540]], *text), ([[20, 550], [60, 550], [60, 600], [20, 600]], *text)]


def cut(height, marks):
    controller = object.__new__(OCRController)
    controller._OCRController__readLines = fakeReadLines
    controller._OCRController__ignoreText = ["manhuadragoncom"]
    controller._OCRController__minConfidence = 0.7
    controller._OCRController__ignoreCutText = True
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

    # el texto cortado por el borde de una zona no cuenta
    assert cut(3000, [4]) == ([], ["0001.jpg"])

    # las páginas se unen en orden y al ancho más repetido
    pages = object.__new__(Images)
    pages._Images__imageInfoList = [[np.full((50, 100, 3), 10, np.uint8), "a"], [np.full((50, 50, 3), 20, np.uint8), "b"],
                                     [np.full((400, 200, 3), 30, np.uint8), "c"], [np.full((50, 100, 3), 40, np.uint8), "d"]]
    (strip, _), = pages.getJoinedImage()
    assert strip.shape == (400, 100, 3)
    assert [strip[y, 0, 0] for y in (49, 50, 149, 150, 349, 350)] == [10, 20, 20, 30, 30, 40]
    with tempfile.TemporaryDirectory() as tmp:
        pages.concatenateImages(tmp)
        assert cv2.imread(os.path.join(tmp, "d_1.jpg")).shape == (400, 100, 3)

    # cada equipo usa su aceleración, y el procesador si no hay ninguna
    cpu = "CPUExecutionProvider"
    for provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
        assert chooseAccelerator([provider, cpu]) == provider
        assert chooseAccelerator([provider, cpu], cpu=True) is None
    assert chooseAccelerator(["AzureExecutionProvider", cpu]) is None
    print("OK")
