
from pypdf import PdfReader


def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


if __name__ == "__main__":
    file_path = "documents/AI_Research.pdf"

    content = load_pdf(file_path)

    print("PDF Loaded Successfully!")
    print("Extracted Text:")
    print(content[:2000])
