import os
import re
import cv2

from difflib import SequenceMatcher
from tqdm import tqdm

LINE_GAP = 25 # píxeles de separación hasta los que dos líneas van en el mismo recorte
CHINESE = re.compile("[\u4e00-\u9fff]")
RAPIDOCR_LANGUAGES = {"en", "es", "fr", "de", "it", "pt"}
# Aceleración de ONNX Runtime, en orden de preferencia: proveedor -> opción de RapidOCR
ACCELERATORS = {
    "CUDAExecutionProvider": "use_cuda", # NVIDIA
    "DmlExecutionProvider": "use_dml", # cualquier tarjeta gráfica en Windows
    "CoreMLExecutionProvider": "use_coreml", # Mac
}
EDGE = 2 # píxeles hasta el borde de la zona analizada con los que un texto se considera cortado
FAST_CANVAS = 1600 # lado máximo, en píxeles, con el que se busca texto en modo rápido
FULL_CANVAS = 2560 # igual a maxHeight: no reduce la imagen

MAX_SAVE_HEIGHT = 60000 # un JPEG no admite más de 65535 píxeles de alto

def chooseAccelerator(available, cpu = False):
    """Returns the first accelerator present in the available ONNX Runtime providers, or None."""
    return None if cpu else next((p for p in ACCELERATORS if p in available), None)

class OCRController:
    __entity = None
    
    __readLines = None
    __data = []

    def __new__(cls, detectLanguage, ignoreText = (), fast = False, engine = "rapidocr", cpu = False):
        if cls.__entity is None:
            cls.__entity = super(OCRController, cls).__new__(cls)
            cls.__entity.__initialize(detectLanguage, ignoreText, fast, engine, cpu)
        return cls.__entity


    def __initialize(self, detectLanguage, ignoreText, fast, engine, cpu):
        self.__ignoreText = [''.join(filter(str.isalnum, t.lower())) for t in ignoreText]
        languages = detectLanguage if isinstance(detectLanguage, list) else [detectLanguage]
        languages = [L.lower() for L in languages]

        if engine == 'easyocr':
            self.__minConfidence = 0.2 # por debajo de esto, lo detectado suele ser un dibujo o una onomatopeya
            self.__ignoreCutText = False # a veces solo lee bien un texto en la zona donde está cortado
            self.__readLines = self.__loadEasyOCR(languages, fast, cpu)
        else:
            self.__minConfidence = 0.7
            self.__ignoreCutText = True
            self.__readLines = self.__loadRapidOCR(languages, cpu)

    # Cada motor se importa solo si se usa, para no tener que instalar los dos.
    # Ambos devuelven una función: imagen -> [(4 puntos, texto, confianza)]

    def __loadEasyOCR(self, languages, fast, cpu):
        import easyocr
        import torch

        gpu = not cpu and (torch.cuda.is_available() or torch.backends.mps.is_available())
        canvasSize = FAST_CANVAS if fast else FULL_CANVAS
        reader = easyocr.Reader(languages, model_storage_directory="models", gpu=gpu)
        print(f"OCR: EasyOCR ({reader.device})")
        return lambda img: reader.readtext(img, batch_size=5, canvas_size=canvasSize)

    def __loadRapidOCR(self, languages, cpu):
        unsupported = set(languages) - RAPIDOCR_LANGUAGES
        if unsupported:
            raise SystemExit(f"RapidOCR is not set up for {', '.join(sorted(unsupported))}. Use --engine easyocr")

        import onnxruntime

        accelerator = chooseAccelerator(onnxruntime.get_available_providers(), cpu)
        if accelerator == "CUDAExecutionProvider" and hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls() # encuentra CUDA aunque esté instalado con pip

        reader, used = self.__createRapidOCR(accelerator)
        # ONNX Runtime pasa al procesador sin avisar si la aceleración no arranca
        if accelerator and used != accelerator:
            print(f"Warning: {accelerator} could not start, using the processor")
            reader, used = self.__createRapidOCR(None)
        print(f"OCR: RapidOCR ({used})")

        def readLines(img):
            result = reader(img)
            if result.boxes is None:
                return []
            lines = []
            for points, text, confidence in zip(result.boxes, result.txts, result.scores):
                if CHINESE.search(text): # onomatopeyas y carteles del original sin traducir
                    continue
                if len(text.strip()) < 2: # una letra suelta suele ser un dibujo
                    confidence = 0
                lines.append((points, text, confidence))
            return lines
        return readLines

    def __createRapidOCR(self, accelerator):
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import ModelType

        params = {
            "Global.use_cls": False, # no hay texto al revés
            "Global.max_side_len": FULL_CANVAS,
            "Global.text_score": 0.0, # la confianza se filtra después
            "Global.log_level": "error",
        }
        if accelerator:
            # el modelo mediano confunde menos dibujos con texto, pero es muy lento en el procesador
            params.update({
                f"EngineConfig.onnxruntime.{ACCELERATORS[accelerator]}": True,
                "Det.model_type": ModelType.MEDIUM,
                "Rec.model_type": ModelType.MEDIUM,
                "Det.limit_side_len": 1200, # amplía las páginas más estrechas antes de buscar texto
            })
        reader = RapidOCR(params=params)
        return reader, reader._load_det_model().session.session.get_providers()[0]

    def __isIgnored(self, text):
        # el OCR lee las marcas de agua con errores, por eso se compara por similitud
        text = ''.join(filter(str.isalnum, text.lower()))
        return any(SequenceMatcher(None, text, ignored).ratio() > 0.55 for ignored in self.__ignoreText)

    def __readText(self, img):
        """
        Runs the OCR on the image.

        Returns:
            list: [box, text, confidence] for each line (confidence 0 for ignored texts).
        """
        boxes = []
        for points, text, confidence in self.__readLines(img):
            x1, x2 = int(min(p[0] for p in points)), int(max(p[0] for p in points))
            y1, y2 = int(min(p[1] for p in points)), int(max(p[1] for p in points))
            boxes.append([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, 0 if self.__isIgnored(text) else confidence])
        return boxes

    def __detectCollisionY_aux(self, list1 , list2):
            dist = LINE_GAP
            p0 = list1[0]
            p2 = list1[2]
            
            if p0[1] - dist < list2[0][1] and list2[0][1] < p2[1] + dist:
                return True
            if p0[1] - dist < list2[1][1] and list2[1][1] < p2[1] + dist:
                return True
            if p0[1] - dist < list2[2][1] and list2[2][1] < p2[1] + dist:
                return True
            if p0[1] - dist < list2[3][1] and list2[3][1] < p2[1] + dist:
                return True
            
            return False
    
    def __detectCollisionY(self, list1 , list2):
        """
            Determines if there is a collision between two lists of points in the Y-axis.

            Args:
            - list1: A list of 4 points representing a rectangle.
            - list2: A list of 4 points representing a rectangle.

            Returns:
            - True if there is a collision between the two lists in the Y-axis, False otherwise.
            """
        return (self.__detectCollisionY_aux(list1, list2) or self.__detectCollisionY_aux(list2, list1))

    def __mergeBoxes(self, boxList):
        mergedList = []
        merge = False

        while boxList: # mientras la lista no esté vacia
            subL1 = boxList.pop(0)
            mergedBox = []

            addBox = True # si se agrega la caja a la lista
            for i in range(len(boxList)):
                subL2 = boxList[i]
                if self.__detectCollisionY(subL1[0], subL2[0]): # pasa las coordenadas de la caja
                    mergedBox = [[[min(subL1[0][0][0], subL2[0][0][0]), min(subL1[0][0][1], subL2[0][0][1])], 
                                [max(subL1[0][1][0], subL2[0][1][0]), min(subL1[0][1][1], subL2[0][1][1])], 
                                [max(subL1[0][2][0], subL2[0][2][0]), max(subL1[0][2][1], subL2[0][2][1])], 
                                [min(subL1[0][3][0], subL2[0][3][0]), max(subL1[0][3][1], subL2[0][3][1])]], subL1[1] + ". " + subL2[1], max(subL1[2], subL2[2])]
                    mergedList.append(mergedBox)

                    boxList.pop(i)

                    merge = True
                    addBox = False
                    break

            if addBox: # no hubo fución
                mergedList.append(subL1)
        
        if merge:
            return self.__mergeBoxes(mergedList) # se llama recursivamente hasta que no haya fuciones
        return mergedList

    def __createMissingBoxes(self, boxList, img):
            """
            Creates missing bounding boxes in a list of bounding boxes.

            Args:
                boxList (list): List of bounding boxes.
                img (numpy array): The image from which the bounding boxes were extracted.

            Returns:
                list: List of bounding boxes with missing boxes added.
            """
            height, width, _ = img.shape

            newList = []
            y = 0 # Y de la caja anterior
            for b in boxList:
                if y < b[0][0][1]:
                    # crear caja faltante
                    newList.append([[[0, y], [width, y], [width, b[0][0][1]], [0, b[0][0][1]]], ""])

                y = b[0][2][1]
                newList.append(b)

            if y < height:
                newList.append([[[0, y], [width, y], [width, height], [0, height]], ""])
            
            return newList

    def __verifyData(self, data, img):
        height, width, _ = img.shape

        # ajusta los puntos de las cajas
        newDataList = []
        for d in data:
            for p in d[0]: # recorta la caja a los bordes de la imagen
                p[0] = min(max(p[0], 0), width)
                p[1] = min(max(p[1], 0), height)
            
            if d[0][0][0] == d[0][1][0] or d[0][0][1] == d[0][3][1]:
                continue
            newDataList.append(d)
        
        return newDataList

    def __process(self, img):
            """
            Processes the given image using OCR to extract text data from it.

            Args:
                img: A numpy array representing the image to be processed.

            Returns:
                None
            """
            height, width, _ = img.shape
            maxHeight = 2560
            self.__data = [] # no heredar las cajas de la imagen anterior
            
            if height > maxHeight:
                for y1 in tqdm(range(0, height, int(maxHeight * 0.8)), desc = "Processing split image with OCR "):
                    y2 = y1 + maxHeight
                    if y2 > height:
                        y2 = height

                    splitImage = img[y1:y2, 0:width]
                    newData = self.__readText(splitImage)
                    if self.__ignoreCutText: # el texto cortado por el borde sale entero en la zona vecina
                        newData = [d for d in newData
                                   if (y1 == 0 or d[0][0][1] > EDGE) and (y2 == height or d[0][2][1] < y2 - y1 - EDGE)]

                    for d in newData:
                        for i in range(len(d[0])): # recorre los puntos de la caja
                            d[0][i][1] += y1 # ajusta el eje y
                    self.__data += self.__mergeBoxes(newData)
            else:
                self.__data = self.__readText(img)
            self.__data = self.__verifyData(self.__mergeBoxes(self.__data), img)
            self.__data = [d for d in self.__data if d[2] >= self.__minConfidence]
            self.__data.sort(key=lambda y: y[0][0][1]) # ordena las cajas por el eje 'Y' del primer punto
    
    def splitImage(self, imagesInfo, output_dir, output_dir2 = None):
            """
            Splits the input image into multiple sub-images based on the detected text boxes.
            Saves each sub-image as a separate file in the specified output directory.

            Args:
                imageInfo: A tuple containing the input image and its name.
                output_dir: The directory where the sub-images will be saved.
                output_dir2: The directory where the sub-images without text will be saved.

            Returns:
                None
            """
            for d in (output_dir, output_dir2):
                if d:
                    os.makedirs(d, exist_ok=True)

            numImagen = 1 # numeración única entre ambas carpetas, en orden de lectura
            for imgInf in tqdm(imagesInfo, desc = "Processing images with OCR"):
                img, imageName = imgInf
                self.__process(img)
                
                width = img.shape[1]
                boxList = self.__createMissingBoxes(self.__data, img)
                for i in tqdm(range(len(boxList)), desc = f"Saving image: {imageName}"):
                    box = boxList[i]
                    dir = output_dir
                    if output_dir2 and not box[1]:
                        dir = output_dir2

                    for y in range(box[0][0][1], box[0][2][1], MAX_SAVE_HEIGHT):
                        splitImage = img[y:min(y + MAX_SAVE_HEIGHT, box[0][2][1]), 0:width]
                        imageName_output = "_".join(filter(None, [f"{numImagen:04d}", imageName])) + ".jpg"
                        cv2.imwrite(os.path.join(dir, imageName_output), splitImage)
                        numImagen += 1