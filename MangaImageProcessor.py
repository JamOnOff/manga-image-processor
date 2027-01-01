import argparse

from Images import Images
from OCRController import OCRController

class MangaImageProcessor:
    __entity = None

    __parser = None
    __args = None

    __Images = None
    __OCRController = None
    def __new__(cls):
        if cls.__entity is None:
            cls.__entity = super(MangaImageProcessor, cls).__new__(cls)
            cls.__entity.__initialize()
        return cls.__entity

    def __initialize(self):
        self.__parser = argparse.ArgumentParser(description='Program to process manga images by cutting or concatenating them.')
        #entradas y salidas basicas
        self.__parser.add_argument('-i', '--input', dest='input', help='Input path (default: input)', default='input')
        self.__parser.add_argument('-o', '--output', dest='output', help='Output path (default: output)', default='output')
        self.__parser.add_argument('-o2', '--output2', dest='output2', help='Optional output path, functional only in OCR mode. Address where non-text images will be saved.', required=False)
        #modo - split - concatenate
        self.__parser.add_argument('-m', '--mode', choices=['s', 'c', 'ocr'], default='ocr', help="Processing mode: 'split', 'concatenate' o 'split-with-ocr' (default)")
        self.__parser.add_argument('-l', '--detect-lang', nargs='+', default='en', help="Language to detect, default = English")
        self.__parser.add_argument('--separate', action='store_true', help='Kept for compatibility: OCR mode always separates images with and without text (output and output_no_text)')
        self.__parser.add_argument('--ignore-text', dest='ignore_text', nargs='*', default=['manhuadragon.com'], help='Watermarks that do not count as text in OCR mode (default: manhuadragon.com)')
        self.__parser.add_argument('--engine', choices=['rapidocr', 'easyocr'], default='rapidocr', help='OCR engine (default: rapidocr)')
        self.__parser.add_argument('--cpu', action='store_true', help='Do not use the graphics card in OCR mode (by default it is used when available)')
        self.__parser.add_argument('--fast', action='store_true', help='Only with --engine easyocr: detect text at reduced resolution: about twice as fast, but may miss some short texts')

        self.__args = self.__parser.parse_args()

        self.__Images = Images(self.__args.input)
        self.__OCRController = OCRController(self.__args.detect_lang, self.__args.ignore_text, self.__args.fast, self.__args.engine, self.__args.cpu)

    def process(self):
        """
        Processes the images based on the mode specified in the command line arguments.

        If the mode is 's', the images are split into individual pages and saved in the output directory.
        If the mode is 'c', the images are concatenated into a single image and saved in the output directory.
        If the mode is 'ocr', each image is split into individual pages and processed using OCR. The resulting text
        files are saved in the output directory.

        Returns:
            None
        """
        output = self.__args.output
        mode = self.__args.mode

        print("\n")
        if mode == 's':
            self.__Images.splitImages(output)
        elif mode == 'c':
            self.__Images.concatenateImages(output)
        else: #ocr
            output2 = self.__args.output2
            
            # Si no se especificó output2, las zonas sin texto van a una carpeta aparte
            if not output2:
                output2 = output + '_no_text'
            
            self.__OCRController.splitImage(self.__Images.getJoinedImage(), output, output2)

        

if __name__ == "__main__":
    mangaImgP = MangaImageProcessor()
    mangaImgP.process()