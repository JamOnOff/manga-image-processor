import os
import cv2

from collections import Counter
from tqdm import tqdm

def extractLetters(s):
    # Función para extraer solo las letras del nombre de la imagen
    return ''.join(filter(str.isalpha, os.path.splitext(s)[0]))

def extractNumbers(s):
    # Función para extraer el número de una cadena
    try:
        numStr = ''.join(filter(str.isdigit, s))
        if numStr != '':
            return int(numStr)
        else:
            return 0
    except ValueError:
        return s

class Images:
    __entity = None
    
    __imageInfoList = [] # lista de las imágenes con su nombre
    def __new__(cls, input_dir):
        if cls.__entity is None:
            cls.__entity = super(Images, cls).__new__(cls)
            cls.__entity.__initialize(input_dir)
        return cls.__entity

    def __initialize(self, input_dir):
        nameList = os.listdir(input_dir)
        nameList.sort(key=extractNumbers)

        for fileName in tqdm(nameList, desc= "Loading images"): # Recorre los archivos de la carpeta de entrada
            if fileName.lower().endswith((".jpg", ".png", ".webp")):
                img = cv2.imread(os.path.join(input_dir, fileName), cv2.IMREAD_COLOR)
                completeImageName = os.path.splitext(fileName)[0]
                imageName = extractLetters(completeImageName)

                self.__imageInfoList.append([img, imageName])
        
    def splitImages(self, output_dir):
            """
            Splits the images vertically in the list and saves them to the designated output directory.

            Args:
                output_dir (str): The directory where the split images will be saved.

            Returns:
                None
            """
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            numImagen = 1
            for imageInfo in self.__imageInfoList:
                image, imageName = imageInfo
                height, width, _ = image.shape
                
                for y1 in tqdm(range(0, height, width), desc = f"Splitting {imageName}"):
                    y2 = y1 + width
                    if y2 > height:
                        y2 = height
                        
                    splitImage = image[y1:y2, 0:width]
                    nombreImagen_salida = imageName + f"_{numImagen}.jpg"
                    
                    dir_salida = os.path.join(output_dir, nombreImagen_salida)
                    cv2.imwrite(dir_salida, splitImage)
                    
                    numImagen += 1

    def getImagesInfoList(self):
        return self.__imageInfoList

    def __imagesWithWidth(self, width):
        # ajusta todas las imágenes a ese ancho, sin deformarlas
        images = []
        for img, _ in self.__imageInfoList:
            if img.shape[1] != width:
                interpolation = cv2.INTER_AREA if img.shape[1] > width else cv2.INTER_CUBIC
                img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=interpolation)
            images.append(img)
        return images

    def getJoinedImage(self):
        """
        Joins all the images into one continuous strip, scaled to the widest one,
        so that the end of each image connects with the start of the next.

        Returns:
            list: The strip and its name, in the same format as getImagesInfoList.
        """
        if not self.__imageInfoList:
            return []

        width = max(img.shape[1] for img, _ in self.__imageInfoList)
        return [[cv2.vconcat(self.__imagesWithWidth(width)), self.__imageInfoList[0][1]]]
    
    def concatenateImages(self, output_dir):
            """
            Concatenates images vertically and saves them as separate files in the specified output directory.
            
            Args:
                output_dir (str): The directory where the concatenated images will be saved.
            """
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            heightSum = 0
            num = 1
            
            pos1 = 0

            # el ancho más repetido; si hay empate, el mayor
            widths = Counter(img.shape[1] for img, _ in self.__imageInfoList)
            imageList = self.__imagesWithWidth(max(widths, key=lambda w: (widths[w], w), default=0))

            for pos2 in tqdm(range(len(imageList)), desc="Concatenating images"):
                imageName = self.__imageInfoList[pos2][1]
                heightImage = imageList[pos2].shape[0]
                if(heightSum + heightImage > 60000):
                    concatImage = cv2.vconcat(imageList[pos1:pos2+1])
                    
                    cv2.imwrite(os.path.join(output_dir, imageName + f"_{num}.jpg"), concatImage)
                    
                    pos1 = pos2 + 1
                    heightSum = 0
                    num += 1
                else:
                    heightSum += heightImage
            
            if(heightSum != 0):
                concatImage = cv2.vconcat(imageList[pos1:])
                cv2.imwrite(os.path.join(output_dir, imageName + f"_{num}.jpg"), concatImage)
