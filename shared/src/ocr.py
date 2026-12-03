from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tesserocr import PSM, RIL, PyTessBaseAPI, iterate_level

LINE_LENGTH = 60


def remove_lines(image: Image.Image) -> Image.Image:
    gray = np.asarray(image.convert("L"))
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LENGTH, 1)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, LINE_LENGTH)))
    mask = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    cleaned = gray.copy()
    cleaned[mask > 0] = 255
    return Image.fromarray(cleaned)


class WordRecognizer:
    def __init__(self, tessdata_dir: Path, languages: str) -> None:
        self._api = PyTessBaseAPI(path=str(tessdata_dir), lang=languages, psm=PSM.SPARSE_TEXT)

    def recognize(self, image: Image.Image) -> dict:
        width, height = image.size
        self._api.SetImage(remove_lines(image))
        self._api.Recognize()

        words, bboxes, confidences = [], [], []
        iterator = self._api.GetIterator()
        if iterator is not None:
            for word in iterate_level(iterator, RIL.WORD):
                text = word.GetUTF8Text(RIL.WORD)
                box = word.BoundingBox(RIL.WORD)
                if not text or not text.strip() or box is None:
                    continue
                x0, y0, x1, y1 = box
                words.append(text.strip())
                bboxes.append([
                    round(1000 * x0 / width),
                    round(1000 * y0 / height),
                    round(1000 * x1 / width),
                    round(1000 * y1 / height),
                ])
                confidences.append(round(word.Confidence(RIL.WORD), 1))

        return {
            "width": width,
            "height": height,
            "words": words,
            "bboxes": bboxes,
            "confidences": confidences,
        }

    def close(self) -> None:
        self._api.End()
