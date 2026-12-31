from __future__ import annotations

import io
import unittest
import zipfile

import docx
import pymupdf

from app.resume_matcher import call_mcp_tool, extract_resume_text, parse_mcp_jobs


class ResumeMatcherTests(unittest.TestCase):
    def test_parse_mcp_jobs_extracts_title_location_and_url(self) -> None:
        sample = """Here are jobs matching "AI":

1. **AI/ML Engineer (GenAI), Mid Level**
   Mode: hybrid | Location: Bengaluru, India | Experience: 5+ yrs
   Apply: https://alumnx.com/jobs/f9e475f8

2. **Founder's Office (AI-Native Operations)**
   Mode: office | Location: Bengaluru, India | Experience: 3+ yrs
   Apply: https://alumnx.com/jobs/e344ff8f
"""
        jobs = parse_mcp_jobs(sample)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0]["title"], "AI/ML Engineer (GenAI), Mid Level")
        self.assertEqual(jobs[0]["location"], "Bengaluru, India")
        self.assertEqual(jobs[0]["url"], "https://alumnx.com/jobs/f9e475f8")

    def test_extract_resume_text_reads_pdf_and_docx(self) -> None:
        pdf_doc = pymupdf.open()
        page = pdf_doc.new_page()
        page.insert_text((72, 72), "Python FastAPI Gemini Engineer")
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()
        self.assertIn("Python FastAPI Gemini Engineer", extract_resume_text("cv.pdf", pdf_bytes))

        word_doc = docx.Document()
        word_doc.add_paragraph("React TypeScript Next.js Developer")
        buf = io.BytesIO()
        word_doc.save(buf)
        self.assertIn("React TypeScript Next.js Developer", extract_resume_text("cv.docx", buf.getvalue()))

    def test_extract_resume_text_reads_docx_textbox_fallback(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/word/document.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                "</Types>",
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                "</Relationships>",
            )
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:pict><v:shape xmlns:v=\"urn:schemas-microsoft-com:vml\">"
                "<v:textbox><w:txbxContent><w:p><w:r><w:t>GenAI Engineer Python</w:t></w:r></w:p></w:txbxContent></v:textbox>"
                "</v:shape></w:pict></w:r></w:p></w:body></w:document>",
            )
        self.assertIn("GenAI Engineer Python", extract_resume_text("textbox_cv.docx", buf.getvalue()))

    def test_post_job_is_blocked(self) -> None:
        import asyncio

        with self.assertRaises(ValueError):
            asyncio.run(call_mcp_tool("post_job", {"jobTitle": "Test"}))


if __name__ == "__main__":
    unittest.main()
