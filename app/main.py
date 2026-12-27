from pathlib import Path
from pypdf import PdfReader


def read_pdf(file_path):

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        print("PDF file not found!")
        return

    reader = PdfReader(pdf_path)

    print(f"Total pages: {len(reader.pages)}")

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        print(f"\n--- Page {page_number} ---")

        print(text if text else "No extractable text found.")


if __name__ == "__main__":

    file_path = "documents/sample.pdf"

    read_pdf(file_path)
