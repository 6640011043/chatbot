import pytesseract
from pdf2image import convert_from_path


# กำหนดตำแหน่ง Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


pdf_path = "documents/คู่มือ_กยศ_2569.pdf"


# PDF -> Image
images = convert_from_path(
    pdf_path
)


print("จำนวนหน้า PDF:", len(images))


# OCR หน้าแรก
text = pytesseract.image_to_string(
    images[0],
    lang="tha+eng"
)


print("\n===== OCR RESULT =====\n")
print(text)
