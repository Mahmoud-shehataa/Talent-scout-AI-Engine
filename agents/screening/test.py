from __future__ import annotations

import logging
# from agents.screening.ingest import IngestError, IngestResult, download_and_extract
# from agents.screening.pipeline.agent import run_stage2
from pathlib import Path
from ingest import download_and_extract
from pipeline.utils import (
    extract_emails,
    extract_phones,
    read_pdf,
    normalize_whitespace,
    read_pdf_from_url,
)

logger = logging.getLogger(__name__)

file_path = Path(r"ai_engine\agents\screening\CV\Abdullah's Resume.pdf")
# file_path = Path(r"https://klroylrfxkhbtkralfwr.supabase.co/storage/v1/object/sign/talent-scout-resumes/applicant-submissions/ec16d1d0-6a62-412d-bc7d-4b5530743155.pdf?token=eyJraWQiOiJzdG9yYWdlLXVybC1zaWduaW5nLWtleV84ZWQyYzQzZi1mMGJkLTQ2ZDEtYjY1OS01OGFhODNlYTAwZjUiLCJhbGciOiJIUzI1NiJ9.eyJ1cmwiOiJ0YWxlbnQtc2NvdXQtcmVzdW1lcy9hcHBsaWNhbnQtc3VibWlzc2lvbnMvZWMxNmQxZDAtNmE2Mi00MTJkLWJjN2QtNGI1NTMwNzQzMTU1LnBkZiIsImlhdCI6MTc4MDA2MTQzMiwiZXhwIjoxNzgwMDY1MDMyfQ.Ba2NbVw3F1p7trlm7S-NFkGrEj0STS4aRxaHIs_lijU)") 

file_url= "https://www.sbs.ox.ac.uk/sites/default/files/2019-01/cv-template.pdf"
# file_url = "https://drive.google.com/drive/u/0/folders/1Zksoyp8lPQ5Zm_tjZY0i9HK901hrF4QR"
# file_url = "https://www.depts.ttu.edu/coe/careers/students/documents/Sample-Resume-2022.pdf"
file_url = "https://bdorecruitment.ie/wp-content/uploads/2015/04/BDO-CV-Template-for-Qualified-Accountants-in-Industry.pdf"
# try:
#     raw_text = read_pdf(file_path)
# except Exception as exc:
#     print(f"PDF parsing failed: {exc}")
#     raw_text = ""

# text = normalize_whitespace(raw_text)
# if not text or len(text.strip()) < 20:
#     print("PDF contains no readable text (or < 20 chars)")

# # ---- contacts ----
# emails = extract_emails(text)
# phones = extract_phones(text)

# print("Extracted Emails:", emails, "Extracted Phones:", phones, "Extracted Text:", text[:2000], "..."   )

# read_result = read_pdf_from_url(file_url)
# print("Extracted Emails:", read_result["emails"], "Extracted Phones:", read_result["phones"], "Extracted Text:",read_result["urls"], read_result["text"][:2000],   )
read_result = read_pdf_from_url(file_url)
print("Extracted Emails:", read_result["emails"], "Extracted Phones:", read_result["phones"], "Extracted URLs:", read_result["urls"], "Extracted Text:",read_result["text"][:2000],   )