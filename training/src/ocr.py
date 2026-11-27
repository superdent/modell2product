"""Texterkennung mit Tesseract auf Wortebene."""

from pathlib import Path

from PIL import Image
from tesserocr import RIL, PyTessBaseAPI, iterate_level


class WordRecognizer:
    def __init__(self, tessdata_dir: Path, languages: str) -> None:
        self._api = PyTessBaseAPI(path=str(tessdata_dir), lang=languages)

    def recognize(self, image: Image.Image) -> dict:
        width, height = image.size
        self._api.SetImage(image)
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
                # Skala 0 bis 1000 wie bei LayoutLM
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
