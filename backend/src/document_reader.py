import io
import threading

import pypdfium2 as pdfium
from PIL import Image, ImageOps, UnidentifiedImageError
from tesserocr import PSM, PyTessBaseAPI

from settings import DPI, OCR_LANGUAGES, ORIENTATION_TESSDATA_DIR, TESSDATA_DIR

from ocr import WordRecognizer

MIN_ORIENTATION_CONFIDENCE = 2.0
IMAGE_FORMATS = {"PNG", "JPEG"}


class UnsupportedDocument(ValueError):
    pass


class UnreadableDocument(ValueError):
    pass


class DocumentReader:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recognizer: WordRecognizer | None = None
        self._orientation: PyTessBaseAPI | None = None

    def _engines(self) -> tuple[WordRecognizer, PyTessBaseAPI]:
        if self._recognizer is None:
            self._recognizer = WordRecognizer(TESSDATA_DIR, OCR_LANGUAGES)
        if self._orientation is None:
            self._orientation = PyTessBaseAPI(path=str(ORIENTATION_TESSDATA_DIR), lang="osd", psm=PSM.OSD_ONLY)
        return self._recognizer, self._orientation

    def read(self, content: bytes, document_type: str) -> tuple[dict, list[str]]:
        pages = load_pages(content)
        record = {"document_type": document_type, "words": [], "bboxes": [], "confidences": [], "word_pages": []}
        notes = []
        with self._lock:
            recognizer, orientation = self._engines()
            for number, page in enumerate(pages):
                page, rotation = upright(orientation, page)
                if rotation:
                    notes.append(f"Seite {number + 1} um {rotation} Grad gedreht")
                try:
                    result = recognizer.recognize(page)
                except RuntimeError:
                    notes.append(f"Seite {number + 1}: kein Text erkannt")
                    continue
                record["words"] += result["words"]
                record["bboxes"] += result["bboxes"]
                record["confidences"] += result["confidences"]
                record["word_pages"] += [number] * len(result["words"])
        if not record["words"]:
            raise UnreadableDocument("Kein Text erkannt")
        return record, notes


def load_pages(content: bytes) -> list[Image.Image]:
    if content.startswith(b"%PDF-"):
        try:
            pdf = pdfium.PdfDocument(content)
        except pdfium.PdfiumError as error:
            raise UnreadableDocument(f"PDF nicht lesbar: {error}") from error
        try:
            return [pdf[index].render(scale=DPI / 72).to_pil().copy() for index in range(len(pdf))]
        finally:
            pdf.close()
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise UnsupportedDocument("Nur PDF, PNG oder JPEG") from error
    if image.format not in IMAGE_FORMATS:
        raise UnsupportedDocument("Nur PDF, PNG oder JPEG")
    return [ImageOps.exif_transpose(image).convert("RGB")]


def upright(orientation: PyTessBaseAPI, image: Image.Image) -> tuple[Image.Image, int]:
    try:
        orientation.SetImage(image)
        result = orientation.DetectOrientationScript()
    except RuntimeError:
        return image, 0
    if not result or result["orient_deg"] == 0 or result["orient_conf"] < MIN_ORIENTATION_CONFIDENCE:
        return image, 0
    return image.rotate(result["orient_deg"], expand=True), result["orient_deg"]
