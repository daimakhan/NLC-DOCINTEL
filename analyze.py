r"""
analyze.py : shows author, editor, dates and signs of editing for a PDF, Word or image file.

Install once:   py -m pip install pypdf pillow
Run:            py analyze.py "C:\path\to\your_file.pdf"
"""

import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

# editing programs that often show up in the metadata of edited files
EDITORS = [
    "photoshop",
    "acrobat",
    "illustrator",
    "gimp",
    "canva",
    "pixlr",
    "snapseed",
    "lightroom",
    "foxit",
    "nitro",
    "sejda",
    "ilovepdf",
    "smallpdf",
    "pdfescape",
    "affinity",
    "picsart",
    "fotor",
]


def show(title, info):
    print(f"\n=== {title} ===")
    for k, v in info.items():
        print(f"{k:<26}: {v if v not in (None, '') else '-'}")


def show_signs(signs):
    print("\n=== Signs of editing ===")
    if not signs:
        print("None found in the metadata and structure.")
    for s in signs:
        print(" *", s)
    print("\nNote: these are clues, not proof. Metadata can be removed or faked.")


def editor_in(text):
    t = (text or "").lower()
    return [e for e in EDITORS if e in t]


def parse_date(s):
    """Understands PDF dates (D:20260105123000), Word dates (2026-01-05T12:30:00Z) and EXIF dates."""
    if not s:
        return None
    s = str(s).strip()
    for pattern, fmt in (
        (r"D:(\d{14})", "%Y%m%d%H%M%S"),
        (r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", "%Y-%m-%dT%H:%M:%S"),
        (r"(\d{4}:\d\d:\d\d \d\d:\d\d:\d\d)", "%Y:%m:%d %H:%M:%S"),
    ):
        m = re.search(pattern, s)
        if m:
            try:
                return datetime.strptime(m.group(1), fmt)
            except ValueError:
                pass
    return None


def nice(s):
    d = parse_date(s)
    return d.strftime("%d %b %Y, %H:%M") if d else s


def analyze_pdf(path):
    from pypdf import PdfReader

    r = PdfReader(path)
    m = r.metadata or {}

    details = {
        "Author": m.get("/Author"),
        "Created with (Creator)": m.get("/Creator"),
        "Last saved with (Producer)": m.get("/Producer"),
        "Created": nice(m.get("/CreationDate")),
        "Last modified": nice(m.get("/ModDate")),
        "Pages": len(r.pages),
    }

    signs = []

    saves = len(re.findall(rb"%%EOF", Path(path).read_bytes()))

    if saves > 1:
        signs.append(
            f"The file was saved {saves} times on top of itself (incremental updates). Edited PDFs often look like this."
        )

    c = parse_date(m.get("/CreationDate"))
    mo = parse_date(m.get("/ModDate"))

    if c and mo and (mo - c).total_seconds() > 60:
        signs.append(
            f"Modified {nice(m.get('/ModDate'))}, which is after it was created ({nice(m.get('/CreationDate'))})."
        )

    found = set(editor_in(m.get("/Creator")) + editor_in(m.get("/Producer")))

    if found:
        signs.append(
            "Editing software named in the metadata (only a clue): "
            + ", ".join(sorted(found))
        )

    show("PDF details", details)
    show_signs(signs)

    return {
        "file_type": "PDF",
        "details": details,
        "signs": signs,
        "note": "These are clues, not proof. Metadata can be removed or faked.",
    }


def analyze_docx(path):
    with zipfile.ZipFile(path) as z:

        def read(name):
            out = {}
            if name in z.namelist():
                for el in ET.fromstring(z.read(name)):
                    out[el.tag.split("}")[-1]] = el.text
            return out

        core = read("docProps/core.xml")
        app = read("docProps/app.xml")

        details = {
            "Author (creator)": core.get("creator"),
            "Last edited by": core.get("lastModifiedBy"),
            "Created": nice(core.get("created")),
            "Last modified": nice(core.get("modified")),
            "Revision number": core.get("revision"),
            "Program": app.get("Application"),
            "Editing time (minutes)": app.get("TotalTime"),
        }

        xml = z.read("word/document.xml")

    ins = xml.count(b"<w:ins ")
    dele = xml.count(b"<w:del ")

    sessions = len(set(re.findall(rb'w:rsid\w*="([0-9A-Fa-f]{8})"', xml)))

    signs = []

    if (
        core.get("creator")
        and core.get("lastModifiedBy")
        and core.get("creator") != core.get("lastModifiedBy")
    ):
        signs.append(
            f"Last saved by '{core.get('lastModifiedBy')}', not by the author '{core.get('creator')}'."
        )

    if ins or dele:
        signs.append(f"Tracked changes found: {ins} insertions, {dele} deletions.")

    try:
        if int(core.get("revision") or 0) > 5:
            signs.append(
                f"High revision number ({core.get('revision')}): saved many times."
            )
    except ValueError:
        pass

    if sessions > 20:
        signs.append(
            f"{sessions} different editing sessions are recorded inside the file."
        )

    c = parse_date(core.get("created"))
    mo = parse_date(core.get("modified"))

    if c and mo and (mo - c).total_seconds() > 86400:
        signs.append(f"Modified {(mo - c).days} day(s) after it was created.")

    show("Word details", details)
    show_signs(signs)

    return {
        "file_type": "DOCX",
        "details": details,
        "signs": signs,
        "tracked_insertions": ins,
        "tracked_deletions": dele,
        "editing_sessions": sessions,
        "note": "These are clues, not proof. Metadata can be removed or faked.",
    }


def analyze_doc(path):
    import win32com.client
    import pythoncom

    pythoncom.CoInitialize()
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False

    doc = None

    try:
        doc = word.Documents.Open(str(Path(path).resolve()), ReadOnly=True)

        props = doc.BuiltInDocumentProperties

        def get_prop(name):
            try:
                return props(name).Value
            except Exception:
                return None

        author = get_prop("Author")
        last_author = get_prop("Last Author")
        revision = get_prop("Revision Number")
        created = get_prop("Creation Date")
        modified = get_prop("Last Save Time")

        details = {
            "Author": (author or "").strip() or "Not available in document metadata",
            "Last edited by": (last_author or "").strip()
            or "Not available in document metadata",
            "Created": str(created) if created else None,
            "Last modified": str(modified) if modified else None,
            "Revision number": revision,
            "Pages": get_prop("Number of Pages"),
            "Words": get_prop("Number of Words"),
        }

        signs = []

        if author and last_author and author.strip() != last_author.strip():
            signs.append(
                f"Last saved by '{last_author}', not the original author '{author}'."
            )

        try:
            if int(revision or 0) > 5:
                signs.append(f"High revision number ({revision}): saved many times.")
        except (ValueError, TypeError):
            pass

        if created and modified:
            try:
                if (modified - created).total_seconds() > 86400:
                    signs.append(
                        "The document was modified more than one day after creation."
                    )
            except (TypeError, AttributeError):
                pass

        show("Old Word (.doc) details", details)
        show_signs(signs)

        return {
            "file_type": "DOC",
            "details": details,
            "signs": signs,
            "note": "These are clues, not proof. Metadata can be removed or faked.",
        }

    finally:
        if doc is not None:
            doc.Close(False)
        word.Quit()


def analyze_image(path):
    from PIL import Image, ExifTags

    with Image.open(path) as im:
        ex = im.getexif()

        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}

        try:
            tags.update(
                {ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()}
            )
        except Exception:
            pass

        software = tags.get("Software") or im.info.get("Software")

        details = {
            "Software": software,
            "Camera": " ".join(
                str(tags.get(k)) for k in ("Make", "Model") if tags.get(k)
            )
            or None,
            "Photo taken": nice(tags.get("DateTimeOriginal")),
            "Last modified (EXIF)": nice(tags.get("DateTime")),
            "Format": im.format,
            "Size (pixels)": f"{im.width} x {im.height}",
        }

    signs = []

    found = editor_in(software)

    if found:
        signs.append(
            "Editing software named in the metadata (only a clue): " + ", ".join(found)
        )

    if not tags and not software:
        signs.append(
            "No metadata at all. It may have been removed, or the image is a screenshot or an export."
        )

    a = parse_date(tags.get("DateTimeOriginal"))
    b = parse_date(tags.get("DateTime"))

    if a and b and abs((b - a).total_seconds()) > 60:
        signs.append(
            "The 'last modified' time differs from the time the photo was taken."
        )

    show("Image details", details)
    show_signs(signs)

    return {
        "file_type": "IMAGE",
        "details": details,
        "signs": signs,
        "note": "These are clues, not proof. Metadata can be removed or faked.",
    }


def main():
    if len(sys.argv) < 2:
        print('Usage: py analyze.py "path\\to\\file"')
        return
    p = Path(sys.argv[1])
    if not p.exists():
        print("File not found:", p)
        return
    print("File:", p.name)
    ext = p.suffix.lower()
    if ext == ".pdf":
        analyze_pdf(p)
    elif ext == ".docx":
        analyze_docx(p)
    elif ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
        analyze_image(p)
    elif ext == ".doc":
        analyze_doc(p)
    else:
        print("This file type is not supported. Use PDF, DOCX, JPG or PNG.")


if __name__ == "__main__":
    main()
