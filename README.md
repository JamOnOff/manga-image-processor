# Manga Image Processor

Program for manga image processing by splitting or concatenating. 

The main function is optical character recognition ([OCR](jaided.ai/easyocr/)) division with layers to crop images up to 60,000 pixels tall while preserving the text separately in the images.

````
-h, --help                                        Print help information
-i, --input       path to folder                  Path to the images to be processed (default: input)
-o, --output      path to folder                  Path to where the images will be saved (default: output)
-o2, --output2    path to folder                  Functional only in OCR mode. Path where non-text images will be saved (default: output path + _no_text)
--separate                                        Kept for compatibility: OCR mode always separates images with and without text
--ignore-text     text [text ...]                 Watermarks that do not count as text in OCR mode (default: manhuadragon.com)
--fast                                            In OCR mode, detect text on a reduced copy: about twice as fast, but may miss some short texts. By default detection uses full resolution (saved images always keep full resolution)
-m, --mode {s, c, ocr}                            Processing mode: 
                                                      split (s): Dividing the image vertically by the width results in images with dimensions of width x width.
                                                      concatenate (c): Vertically concatenate images. If the height limit of a single image is exceeded, several images will be created.
                                                      split-with-ocr (ocr): The software detects the text within the image and separates it vertically into individual images without causing any harm to the text (default).

-l, --detect-lang { jaided.ai/easyocr/ }          Language to detect (ko, en, es, ...), default = English (en)

````

## Ejemplos de uso

### Uso básico (usa carpetas por defecto)
Coloca las imágenes en la carpeta `input` y ejecuta:
```bash
python MangaImageProcessor.py
```
Las imágenes con texto se guardarán en `output` y las zonas sin texto en `output_no_text`.
Ambas carpetas comparten una numeración única (`0001`, `0002`, ...) en orden de lectura.

Las páginas se leen según los números de su nombre (`001.webp`, `002.webp`, ...). Si los nombres no indican el orden, hay que renombrarlas antes.

### Especificar carpetas personalizadas
```bash
python MangaImageProcessor.py -i mi_carpeta_entrada -o mi_carpeta_salida
```

### Modo split o concatenate
```bash
python MangaImageProcessor.py -i input -o output -m s  # Split
python MangaImageProcessor.py -i input -o output -m c  # Concatenate
```

### Detectar múltiples idiomas
```bash
python MangaImageProcessor.py -l en es ko
```
