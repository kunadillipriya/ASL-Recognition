import cv2
import os

image_path = r"C:/Users/kdill/Downloads/SignLanguageRecognition/sample.jpg"

print("Current directory:", os.getcwd())
print("Image exists:", os.path.exists(image_path))

img = cv2.imread(image_path)

print("Image object:", img)

if img is None:
    print("ERROR: Could not load image.")
else:
    print("SUCCESS: Image loaded.")
import os
print(os.path.exists("sample.jpg"))    