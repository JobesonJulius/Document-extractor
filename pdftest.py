import pdfplumber

pdf_path = r"C:\Users\Jobeson Julius\OneDrive\Desktop\MyPrograms\medical.pdf"

with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        print(page.extract_text())
