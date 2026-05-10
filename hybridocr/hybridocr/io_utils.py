from __future__ import annotations

from pathlib import Path

pdf_suffixes = ["pdf"]
image_suffixes = ["png", "jpeg", "jp2", "webp", "gif", "bmp", "jpg", "tiff"]
docx_suffixes = ["docx"]
pptx_suffixes = ["pptx"]
xlsx_suffixes = ["xlsx"]
office_suffixes = docx_suffixes + pptx_suffixes + xlsx_suffixes


def read_fn(path: str | Path, file_suffix: str | None = None) -> bytes:
    from hybridocr.utils.guess_suffix_or_lang import guess_suffix_by_bytes
    from hybridocr.utils.pdf_image_tools import images_bytes_to_pdf_bytes

    if not isinstance(path, Path):
        path = Path(path)

    with open(path, "rb") as input_file:
        file_bytes = input_file.read()

    if file_suffix is None:
        file_suffix = guess_suffix_by_bytes(file_bytes, path)

    if file_suffix in image_suffixes:
        return images_bytes_to_pdf_bytes(file_bytes)
    if file_suffix in pdf_suffixes + office_suffixes:
        return file_bytes

    raise ValueError(f"Unknown file suffix: {file_suffix}")




