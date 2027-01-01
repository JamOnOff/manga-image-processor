# Manga Image Processor

A command-line program that cuts manga and webtoon pages without splitting the text.

In its main mode, it joins all the pages into one continuous strip, finds the text with OCR, and cuts around it. Text that was split between two pages comes out whole. It can also cut pages at a fixed height or concatenate them.

## Installation

You need Python 3.11 or later. Everything is installed inside the project folder.

Windows:

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt
```

Linux and macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
```

The examples below use `python` for the Python inside `.venv`.

### Hardware acceleration

The program picks the acceleration available on your machine, or uses the processor if there is none. It prints which one it is using when it starts. Use `--cpu` to turn acceleration off.

| Machine | File to install | Acceleration |
|---|---|---|
| Windows with an AMD, Intel or NVIDIA graphics card | `requirements.txt` | DirectML |
| Windows or Linux with an NVIDIA graphics card | `requirements-cuda.txt` | CUDA 12 |
| macOS | `requirements.txt` | CoreML |
| Linux without an NVIDIA graphics card | `requirements.txt` | None (processor) |

Install only one of these files in each environment, because the ONNX Runtime packages conflict with each other.

DirectML (Radeon RX 580) and the processor have been tested on Windows. CUDA, CoreML and Linux have not been tested.

## Usage

Put the images (`.jpg`, `.png` or `.webp`) in the `input` folder and run:

```bash
python MangaImageProcessor.py
```

- Cuts with text are saved in `output`, and areas without text in `output_no_text`.
- Both folders share one numbering (`0001`, `0002`, ...) in reading order.
- If the pages have different widths, they are scaled to the most common width.

Pages are read in the order of the numbers in their file names (`001.webp`, `002.webp`, ...). If the names do not follow the reading order, rename the files first.

### More examples

```bash
# Choose the folders
python MangaImageProcessor.py -i my_pages -o my_cuts

# Ignore other watermarks
python MangaImageProcessor.py --ignore-text example.com "Example Scans"

# Cut at a fixed height, equal to the image width
python MangaImageProcessor.py -m s

# Concatenate the pages vertically (scaled to the most common width)
python MangaImageProcessor.py -m c
```

### Options

| Option | Description |
|---|---|
| `-h`, `--help` | Show the help. |
| `-i`, `--input` | Folder with the images. Default: `input`. |
| `-o`, `--output` | Folder for the results. Default: `output`. |
| `-o2`, `--output2` | OCR mode: folder for areas without text. Default: the output folder name plus `_no_text`. |
| `-m`, `--mode` | `ocr` (default): cut around the text. `s`: cut at a fixed height. `c`: concatenate. |
| `-l`, `--detect-lang` | Languages of the text. Default: `en`. |
| `--ignore-text` | Watermarks that do not count as text. Default: `manhuadragon.com`. |
| `--engine` | OCR engine: `rapidocr` (default) or `easyocr`. |
| `--cpu` | Do not use hardware acceleration. |
| `--fast` | EasyOCR only: detect text at a lower resolution. It is about twice as fast, but may miss short texts. |
| `--separate` | Has no effect. Kept so that older commands still work. |

## OCR engines

**RapidOCR** is the default. It accepts English, Spanish, French, German, Italian and Portuguese (`en`, `es`, `fr`, `de`, `it`, `pt`), but has only been tested with English. It ignores Chinese characters, such as untranslated sound effects.

With hardware acceleration it uses the medium models, which mistake fewer drawings for text. They are downloaded into `.venv` the first time (139 MB). On the processor it uses the small models, because the medium ones would be too slow.

**EasyOCR** supports [more languages](https://www.jaided.ai/easyocr/), but is much slower. It uses CUDA if the installed PyTorch supports it. Install it in a separate environment with Python 3.10:

```bash
py -3.10 -m venv .venv-easyocr
.venv-easyocr\Scripts\python -m pip install --no-cache-dir -r requirements-easyocr.txt
.venv-easyocr\Scripts\python MangaImageProcessor.py --engine easyocr -l ko en
```

It downloads its models to the `models` folder the first time.

## Tests

```bash
python test_ocr_controller.py
```
