import re
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import cv2
import numpy as np
from pdf2image import pdfinfo_from_path
from flask import Flask, render_template, request, send_from_directory
import os

def find_field(patterns, text, flags=re.I):
    for p in patterns:
        m = re.search(p, text, flags)
        if m:
            return m.group(1).strip()
    return None


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

POPPLER_PATH = r"C:\Users\Jobeson Julius\OneDrive\Desktop\MyPrograms\Release-25.12.0-0\poppler-25.12.0\Library\bin"


print("✅ app.py loaded")
print("📁 UPLOAD FOLDER:", UPLOAD_FOLDER)


def deskew_image(pil_image):
    """
    Takes a PIL image, returns a deskewed PIL image
    """

    # Convert PIL → OpenCV
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Invert colors (text should be white)
    gray = cv2.bitwise_not(gray)

    # Threshold
    thresh = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]

    # Get coordinates of text
    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return pil_image  # blank page safeguard

    # Compute angle
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Rotate image
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return Image.fromarray(rotated)

# ================== GENERIC DATA EXTRACTION ==================

def extract_generic_data(text):
    data = {}

    # -------- BASIC STATS --------
    data["Total Characters"] = len(text)
    data["Total Words"] = len(text.split())

    # -------- DATES --------
    dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text)
    if dates:
        data["Detected Dates"] = ", ".join(sorted(set(dates))[:5])

    # -------- EMAILS --------
    emails = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    if emails:
        data["Email IDs"] = ", ".join(sorted(set(emails))[:3])

    # -------- PHONE NUMBERS --------
    phones = re.findall(r"\b\d{10}\b", text)
    if phones:
        data["Phone Numbers"] = ", ".join(sorted(set(phones))[:3])

    # -------- LARGE NUMBERS (amounts, IDs) --------
    numbers = re.findall(r"\b\d{4,}\b", text)
    if numbers:
        data["Important Numbers"] = ", ".join(sorted(set(numbers))[:5])

    return data

# ================== TEXT NORMALIZATION ==================
def normalize_text(text):
    text = text.lower()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text


# ================== DOCUMENT CLASSIFIER ==================
def classify_document(text):

    t = text.replace(" ", "")

    # ======================================================
    # 1. MEDICAL DOCUMENTS (OLD – KEEP)
    # ======================================================
    medical_keywords = [
        "hospital", "clinic", "patient", "diagnosis", "treatment",
        "doctor", "physician", "consultant",
        "laboratory", "lab", "report", "test", "investigation",
        "hemoglobin", "haemoglobin", "wbc", "rbc", "platelet",
        "cholesterol", "glucose", "sugar", "serum", "urine",
        "xray", "xray", "ctscan", "mri", "ultrasound", "ecg",
        "admission", "discharge", "summary",
        "prescription", "tablet", "capsule", "medicine",
        "referencerange", "observedvalue", "result","health","medical",
        "immunization", "vaccination", "allergy", "symptom","healthcare",
        "pharmacy", "pharmaceutical"
    ]

    if sum(1 for k in medical_keywords if k in t) >= 3:
        return "Medical Report / Medical Document"

    # ======================================================
    # 2. PASSPORT (NEW)
    # ======================================================
    passport_keywords = [
        "passport", "republicofindia", "passportno",
        "passportnumber", "nationality",
        "placeofissue", "dateofissue", "dateofexpiry"
    ]

    if sum(1 for k in passport_keywords if k in t) >= 2:
        return "Passport"

    # ======================================================
    # 3. VISA (NEW)
    # ======================================================
    visa_keywords = [
        "visa", "typeofvisa", "visanumber",
        "entry", "exit", "singleentry", "multipleentry",
        "immigration", "foreigners"
    ]

    if sum(1 for k in visa_keywords if k in t) >= 2:
        return "Visa Document"

    # ======================================================
    # 4. PASSPORT / VISA RENEWAL (NEW)
    # ======================================================
    renewal_keywords = [
        "renewal", "reissue", "extension",
        "expired", "validityextended", "applicationforrenewal"
    ]

    if any(k in t for k in renewal_keywords) and (
        "passport" in t or "visa" in t
    ):
        return "Passport / Visa Renewal Document"

    # ======================================================
    # 5. IMMIGRATION / TRAVEL (NEW)
    # ======================================================
    if any(k in t for k in [
        "immigrationdepartment", "arrival", "departure",
        "entrypermit", "frro"
    ]):
        return "Immigration / Travel Document"

    # ======================================================
    # 6. IDENTITY DOCUMENTS (OLD – KEEP)
    # ======================================================
    if any(k in t for k in [
        "aadhaar", "uidai", "uniqueidentificationauthority"
    ]):
        return "Aadhaar Card"

    if any(k in t for k in [
        "pancard", "incometaxdepartment", "permanentaccountnumber"
    ]):
        return "PAN Card"

    if any(k in t for k in [
        "voterid", "electioncommissionofindia"
    ]):
        return "Voter ID"

    # ======================================================
    # 7. LICENSES (OLD + NEW)
    # ======================================================
    if any(k in t for k in [
        "drivinglicence", "drivinglicense", "dlno", "transportdepartment"
    ]):
        return "Driving License"

    if any(k in t for k in [
        "certificateofregistration", "motorvehicle"
    ]):
        return "Vehicle Registration Certificate (RC)"

    if any(k in t for k in [
        "tradelicense", "professionallicense", "licenceno"
    ]):
        return "Professional / Trade License"

    # ======================================================
    # 8. CERTIFICATES (OLD – KEEP)
    # ======================================================
    if any(k in t for k in [
        "birthcertificate", "dateofbirth", "placeofbirth"
    ]):
        return "Birth Certificate"

    if any(k in t for k in [
        "degree", "bachelor", "master", "university", "college",
        "marksheet", "transcript"
    ]):
        return "Educational / Degree Certificate"

    if any(k in t for k in [
        "experiencecertificate", "towhomsoeveritmayconcern"
    ]):
        return "Experience Certificate"

    # ======================================================
    # 9. WORK / FINANCE (OLD – KEEP)
    # ======================================================
    if any(k in t for k in [
        "salaryslip", "payslip", "netpay"
    ]):
        return "Salary Slip / Payslip"

    if any(k in t for k in [
        "bankstatement", "accountnumber", "ifsc"
    ]):
        return "Bank Statement"

    if any(k in t for k in [
        "invoice", "bill", "gst", "totalamount"
    ]):
        return "Invoice / Bill"

    if any(k in t for k in [
        "projectreport", "employeeid", "organization"
    ]):
        return "Work / Office Document"

    # ======================================================
    # 10. LEGAL / GOVERNMENT (OLD – KEEP)
    # ======================================================
    if any(k in t for k in [
        "court", "legalnotice", "advocate"
    ]):
        return "Legal / Court Document"

    if any(k in t for k in [
        "governmentofindia", "ministryof"
    ]):
        return "Government Document"
    
    # ======================================================
    # COMPLIANCE CERTIFICATE / RENEWAL (NEW)
    # ======================================================
    compliance_keywords = [
        "compliance", "certificate", "regulatory",
        "pollution", "environmental",
        "fire safety", "firesafety",
        "factory", "labour", "labor",
        "shop and establishment", "shopandestablishment",
        "iso", "quality management",
        "safety audit", "inspection"
    ]

    renewal_keywords = [
        "renewal", "renewed", "extension",
        "validity", "expiry", "expired",
        "revalidation", "reissue"
    ]

    if (
        any(k.replace(" ", "") in t for k in compliance_keywords)
        and any(k in t for k in renewal_keywords)
    ):
        return "Compliance Certificate Renewal Document"

    # -------- NON-RENEWAL COMPLIANCE CERTIFICATE --------
    if any(k.replace(" ", "") in t for k in compliance_keywords):
        return "Compliance Certificate"


    # ======================================================
    return "Unknown Document"

# ================== MEDICAL FIELD KEYWORDS ==================
MEDICAL_FIELD_KEYWORDS = {
    "Blood Sugar (Fasting)": [
        "fasting blood sugar", "fbs", "fasting glucose", "blood sugar fasting"
    ],
    "Blood Sugar (Random)": [
        "random blood sugar", "rbs", "random glucose"
    ],
    "HbA1c": [
        "hba1c", "glycated hemoglobin", "glycosylated hemoglobin"
    ],
    "Hemoglobin": [
        "hemoglobin", "haemoglobin", "hb"
    ],
    "Total Cholesterol": [
        "total cholesterol", "cholesterol total"
    ],
    "HDL Cholesterol": [
        "hdl cholesterol", "hdl"
    ],
    "LDL Cholesterol": [
        "ldl cholesterol", "ldl"
    ],
    "Triglycerides": [
        "triglycerides", "tg"
    ],
    "WBC Count": [
        "wbc", "white blood cell", "leukocyte"
    ],
    "RBC Count": [
        "rbc", "red blood cell", "erythrocyte"
    ],
    "Platelet Count": [
        "platelet", "platelets", "plt"
    ],
    "Creatinine": [
        "creatinine", "serum creatinine"
    ],
    "Urea": [
        "urea", "blood urea"
    ],
    "Uric Acid": [
        "uric acid"
    ],
    "SGOT (AST)": [
        "sgot", "ast"
    ],
    "SGPT (ALT)": [
        "sgpt", "alt"
    ],
    "TSH": [
        "tsh", "thyroid stimulating hormone"
    ]
}


def normalize_medical_text(text):
    text = text.lower()

    # --------------------------------------------------
    # 1. BASIC OCR CLEANUP (OLD FIXES)
    # --------------------------------------------------
    # Collapse excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Fix common broken words from skew
    text = text.replace("glu cose", "glucose")
    text = text.replace("blo od", "blood")
    text = text.replace("hemo globin", "hemoglobin")
    text = text.replace("haemo globin", "haemoglobin")
    text = text.replace("choles terol", "cholesterol")

    # Fix broken abbreviations
    text = re.sub(r"h\s*b\s*a\s*1\s*c", "hba1c", text)
    text = re.sub(r"h\s*b", "hb", text)

    # --------------------------------------------------
    # 2. WBC-SPECIFIC ROBUST FIXES (NEW)
    # --------------------------------------------------
    # Merge spaced letters: W B C -> WBC
    text = re.sub(r"w\s*b\s*c", "wbc", text)

    # Handle joined forms: WBC801 / W801
    text = re.sub(r"wbc(?=\d)", "wbc ", text)

    # If 'W' directly followed by 3–5 digits, assume WBC
    text = re.sub(r"\bw(?=\d{3,5})", "wbc ", text)

    # --------------------------------------------------
    # 3. GENERAL OCR JOIN FIXES
    # --------------------------------------------------
    # Separate letters from numbers (e.g., Hb13.4 → Hb 13.4)
    text = re.sub(r"([a-z])(\d)", r"\1 \2", text)

    # Separate numbers from letters (e.g., 13.4mg → 13.4 mg)
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)

    return text



# ================== DATA EXTRACTION (MEDICAL) ==================
def extract_medical_idp_data(text):
    data = {}
    clean_text = normalize_medical_text(text)

    # ==================================================
    # 1. WBC COUNT (VERY STRICT & SAFE)
    # ==================================================
    wbc_match = re.search(
        r"\bwbc\b[^0-9]{0,8}(\d{3,5})",
        clean_text
    )

    if wbc_match:
        wbc_value = int(wbc_match.group(1))

        # Medical sanity range
        if 1000 <= wbc_value <= 50000:
            data["WBC Count"] = wbc_value

    # ==================================================
    # 2. OTHER MEDICAL PARAMETERS (ROBUST)
    # ==================================================
    for field, keywords in MEDICAL_FIELD_KEYWORDS.items():

        # Skip WBC (already handled)
        if field == "WBC Count":
            continue

        for kw in keywords:
            # Allow broken spacing and OCR noise
            kw_pattern = kw.replace(" ", r"\s*")

            # Flexible value pattern
            pattern = rf"{kw_pattern}[^0-9]{{0,10}}(\d+(?:\.\d+)?)"

            match = re.search(pattern, clean_text)
            if not match:
                continue

            value = match.group(1)

            # ---------------- SANITY FILTERS ----------------
            try:
                num_val = float(value)
            except ValueError:
                continue

            # Field-specific sanity checks
            if field in ["Hemoglobin", "HbA1c"] and not (1 <= num_val <= 25):
                continue

            if "Sugar" in field and not (30 <= num_val <= 600):
                continue

            if field == "Platelet Count" and not (10000 <= num_val <= 1000000):
                continue

            if field == "Creatinine" and not (0.1 <= num_val <= 20):
                continue

            if field == "Urea" and not (1 <= num_val <= 300):
                continue

            # Passed all checks → accept value
            data[field] = value
            break  # stop after first valid match

    return data



# ================== DATA EXTRACTION (PASSPORT) ==================
def extract_passport_data(text):
    data = {}

    pno = re.search(r"[A-Z]{1}[0-9]{7}", text)
    if pno:
        data["Passport Number"] = pno.group()

    dob = re.search(r"date\s*of\s*birth[:\-]?\s*([\d/]+)", text, re.I)
    if dob:
        data["Date of Birth"] = dob.group(1)

    nationality = re.search(r"nationality[:\-]?\s*(\w+)", text, re.I)
    if nationality:
        data["Nationality"] = nationality.group(1)

    return data

# ================== DATA EXTRACTION (VISA) ==================
def extract_visa_data(text):
    data = {}

    vno = re.search(r"visa\s*number[:\-]?\s*([A-Z0-9]+)", text, re.I)
    if vno:
        data["Visa Number"] = vno.group(1)

    expiry = re.search(r"expiry\s*date[:\-]?\s*([\d/]+)", text, re.I)
    if expiry:
        data["Expiry Date"] = expiry.group(1)

    return data

# ================== DATA EXTRACTION (COMPLIANCE CERTIFICATE) ==================

def extract_compliance_data(text):
    data = {}

    cert = re.search(r"(iso\s*\d+|fire\s*safety|pollution\s*control)", text, re.I)
    if cert:
        data["Certificate Type"] = cert.group()

    valid = re.search(r"valid(?:ity)?\s*(till|upto)?\s*([\d/]+)", text, re.I)
    if valid:
        data["Valid Till"] = valid.group(2)

    return data

def extract_aadhaar_data(text):
    return {
        "Aadhaar Number": find_field([r"\b(\d{4}\s\d{4}\s\d{4})\b"], text),
        "Name": find_field([r"name[:\-]?\s*([a-z\s]+)"], text),
        "Date of Birth": find_field([r"dob[:\-]?\s*([\d/]+)"], text),
        "Gender": find_field([r"\b(male|female|other)\b"], text),
    }

def extract_pan_data(text):
    return {
        "PAN Number": find_field([r"\b([A-Z]{5}[0-9]{4}[A-Z])\b"], text),
        "Name": find_field([r"name[:\-]?\s*([a-z\s]+)"], text),
        "Date of Birth": find_field([r"date\s*of\s*birth[:\-]?\s*([\d/]+)"], text),
    }

def extract_driving_license_data(text):
    return {
        "License Number": find_field([r"dl\s*no[:\-]?\s*([A-Z0-9]+)"], text),
        "Name": find_field([r"name[:\-]?\s*([a-z\s]+)"], text),
        "Validity": find_field([r"valid\s*till[:\-]?\s*([\d/]+)"], text),
    }

def extract_invoice_data(text):
    return {
        "Invoice Number": find_field([r"invoice\s*no[:\-]?\s*([A-Z0-9\-]+)"], text),
        "Invoice Date": find_field([r"invoice\s*date[:\-]?\s*([\d/]+)"], text),
        "Total Amount": find_field([r"total\s*amount[:\-]?\s*([\d,.]+)"], text),
        "GST Number": find_field([r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][A-Z0-9]{3})\b"], text),
    }


# ================== RUN IDP BASED ON DOC TYPE ==================
def run_idp(doc_type, text):
    result = {}

    # Generic data for ALL documents
    result.update(extract_generic_data(text))

    # Type-specific extraction
    if "Medical" in doc_type:
        result.update(extract_medical_idp_data(text))

    elif "Passport" in doc_type:
        result.update(extract_passport_data(text))

    elif "Visa" in doc_type:
        result.update(extract_visa_data(text))

    elif "Compliance" in doc_type:
        result.update(extract_compliance_data(text))

    return result




def keyword_summary(text):
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    freq = {}

    for w in words:
        freq[w] = freq.get(w, 0) + 1

    top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:5]

    return ", ".join([f"{k} ({v})" for k, v in top])

# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------- UPLOAD ----------------
from pdf2image import convert_from_path
import pytesseract

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]
    safe_name = file.filename.replace(" ", "_")
    file_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(file_path)

    print("✅ FILE SAVED:", file_path)

    # ===============================
    # STEP 2: GENERIC DOCUMENT METADATA
    # ===============================
    structured_data = {}

    try:
        info = pdfinfo_from_path(file_path, poppler_path=POPPLER_PATH)
        structured_data["Total Pages"] = info.get("Pages", 1)
    except Exception as e:
        structured_data["Total Pages"] = "Unknown"

    structured_data["File Name"] = safe_name
    structured_data["File Type"] = "PDF"

    # ===============================
    # STEP 3: TEXT EXTRACTION
    # ===============================
    full_text = ""

    images = convert_from_path(file_path, poppler_path=POPPLER_PATH)
    for img in images:
        img = deskew_image(img)
        full_text += pytesseract.image_to_string(img, config="--psm 6")

    clean_text = normalize_text(full_text)

    # ===============================
    # STEP 4: CLASSIFICATION + IDP
    # ===============================
    doc_type = classify_document(clean_text)
    structured_data.update(run_idp(doc_type, full_text))

    return render_template(
        "result.html",
        document_type=doc_type,
        structured_data=structured_data,
        extracted_text=full_text,
        file_name=safe_name
    )



# ---------------- SERVE FILE ----------------

@app.route("/uploads/<path:filename>", endpoint="uploaded_file")
def serve_uploaded_file(filename):
    print("📤 SERVING FILE:", filename)
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/testpdf")
def testpdf():
    files = os.listdir(UPLOAD_FOLDER)
    if not files:
        return "NO FILES FOUND"
    return send_from_directory(UPLOAD_FOLDER, files[0], as_attachment=False)

# ---------------- DEBUG ROUTES ----------------
print("\n=== REGISTERED ROUTES ===")
for rule in app.url_map.iter_rules():
    print(rule.endpoint, "->", rule.rule)
print("========================\n")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)