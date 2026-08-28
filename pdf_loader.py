from langchain_community.document_loaders import PyPDFLoader

from langchain_core.documents import Document

from pdf2image import convert_from_path

import os
import logging
import pytesseract
from config import TESSERACT_CMD, POPPLER_PATH

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Set tesseract command path
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD



def load_single_pdf(pdf_path):
    documents = []
    file_name = os.path.basename(pdf_path)
    abs_pdf_path = os.path.abspath(pdf_path)

    try:
        loader = PyPDFLoader(abs_pdf_path)
        pdf_docs = loader.load()
    except Exception as e:
        logging.warning(f"Failed to load text from {file_name} with PyPDFLoader: {e}")
        pdf_docs = []

    has_text = False
    for doc in pdf_docs:
        if doc.page_content.strip():
            has_text = True
            doc.metadata["source_type"] = "text"
            doc.metadata["filename"] = file_name
            documents.append(doc)

    if not has_text:
        logging.info(f"ไฟล์ {file_name} เป็นไฟล์สแกน กำลังประมวลผล OCR...")
        try:
            if POPPLER_PATH:
                images = convert_from_path(abs_pdf_path, poppler_path=POPPLER_PATH)
            else:
                images = convert_from_path(abs_pdf_path)
        except Exception as e:
            logging.error(f"Failed to convert {file_name} to images for OCR: {e}")
            images = []

        for page_idx, image in enumerate(images):
            try:
                ocr_text = pytesseract.image_to_string(image, lang="tha+eng")
                if ocr_text.strip():
                    documents.append(
                        Document(
                            page_content=ocr_text,
                            metadata={
                                "page": page_idx,
                                "source_type": "ocr",
                                "filename": file_name
                            }
                        )
                    )
            except Exception as e:
                logging.error(f"OCR failed on page {page_idx} of {file_name}: {e}")

    return documents


def load_pdfs_from_directory(directory_path):
    all_documents = []
    
    # Ensure the directory exists
    if not os.path.isdir(directory_path):
        logging.error(f"Directory not found: {directory_path}")
        return all_documents

    for filename in os.listdir(directory_path):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(directory_path, filename)
            logging.info(f"กำลังอ่านไฟล์: {filename}...")
            docs = load_single_pdf(pdf_path)
            all_documents.extend(docs)

    logging.info(f"รวมข้อมูลทั้งหมดเรียบร้อย: {len(all_documents)} หน้า")
    return all_documents