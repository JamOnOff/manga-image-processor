import os
import cv2
import easyocr
import torch

from difflib import SequenceMatcher
from easyocr.utils import get_paragraph
from tqdm import tqdm

MIN_CONFIDENCE = 0.24 # por debajo de esto, lo detectado suele ser un dibujo o una onomatopeya
FAST_CANVAS = 1280 # lado máximo, en píxeles, con el que se busca texto en modo rápido
FULL_CANVAS = 2560 # igual a maxHeight: no reduce la imagen

class OCRController:
    __entity = None
    
    __reader = None
    __data = []

    def __new__(cls, detectLanguage, ignoreText = (), fast = False):
        if cls.__entity is None:
            cls.__entity = super(OCRController, cls).__new__(cls)
            cls.__entity.__initialize(detectLanguage, ignoreText, fast)
        return cls.__entity


    def __initialize(self, detectLanguage, ignoreText, fast):
        self.__canvasSize = FAST_CANVAS if fast else FULL_CANVAS
        self.__ignoreText = [''.join(filter(str.isalnum, t.lower())) for t in ignoreText]

        # Verifica si CUDA (GPU) está disponible
        if torch.cuda.is_available():
            self.__device = 'cuda'
        else:
            self.__device = 'cpu'

        # Inicializa EasyOCR con el dispositivo apropiado
        if isinstance(detectLanguage, list):
            self.__reader = easyocr.Reader([L.lower() for L in detectLanguage], model_storage_directory="models", gpu=self.__device)
        else:
            self.__reader = easyocr.Reader([detectLanguage.lower()], model_storage_directory="models", gpu=self.__device)

    def __isIgnored(self, text):
        # el OCR lee las marcas de agua con errores, por eso se compara por similitud
        text = ''.join(filter(str.isalnum, text.lower()))
        return any(SequenceMatcher(None, text, ignored).ratio() > 0.55 for ignored in self.__ignoreText)

    def __readText(self, img):
        """
        Runs the OCR and groups the lines into paragraphs, like readtext(paragraph=True),
        but keeping the best confidence of each paragraph (0 for ignored texts).

        Returns:
            list: [box, text, confidence] for each paragraph.
        """
        lines = self.__reader.readtext(img, batch_size=5, canvas_size=self.__canvasSize)
        boxes = []
        for box, text in get_paragraph(lines, x_ths=1.0, y_ths=0.5):
            confidence = 0
            for points, lineText, lineConfidence in lines:
                x = sum(p[0] for p in points) / 4
                y = sum(p[1] for p in points) / 4
                inside = box[0][0] <= x <= box[2][0] and box[0][1] <= y <= box[2][1]
                if inside and not self.__isIgnored(lineText):
                    confidence = max(confidence, lineConfidence)
            boxes.append([box, text, confidence])
        return boxes

    def __detectCollisionY_aux(self, list1 , list2):
            dist = 10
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

                    for d in newData:
                        for i in range(len(d[0])): # recorre los puntos de la caja
                            d[0][i][1] += y1 # ajusta el eje y
                    self.__data += self.__mergeBoxes(newData)
            else:
                self.__data = self.__readText(img)
            self.__data = self.__verifyData(self.__mergeBoxes(self.__data), img)
            self.__data = [d for d in self.__data if d[2] >= MIN_CONFIDENCE]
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
                    splitImage = img[box[0][0][1]:box[0][2][1], 0:width]

                    dir = output_dir
                    if output_dir2 and not box[1]:
                        dir = output_dir2

                    imageName_output = "_".join(filter(None, [f"{numImagen:04d}", imageName])) + ".jpg"
                    cv2.imwrite(os.path.join(dir, imageName_output), splitImage)
                    numImagen += 1