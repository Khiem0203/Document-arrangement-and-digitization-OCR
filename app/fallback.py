"""Fallback crops for chinhly when the detector misses a region: Vintern transcribes, code extracts fields."""
import os
import re

import cv2

from .prompts import PROMPT_MAPPING
from .utils import (_moc_dia_danh, _moc_key, chuan_hoa_tac_gia, dua_don_vi_len_truoc, fix_place_names,
                    normalize_summary_case)

TEXT_PROMPT = PROMPT_MAPPING["FALLBACK_TEXT"]
# Document types from Article 7 of Decree 30/2020, plus a few common ones; official letters have no type line
DOC_TYPES = (
    "NGHỊ QUYẾT", "QUYẾT ĐỊNH", "CHỈ THỊ", "QUY CHẾ", "QUY ĐỊNH", "THÔNG CÁO", "THÔNG BÁO", "HƯỚNG DẪN",
    "CHƯƠNG TRÌNH", "KẾ HOẠCH", "PHƯƠNG ÁN", "ĐỀ ÁN", "DỰ ÁN", "BÁO CÁO", "BIÊN BẢN", "TỜ TRÌNH", "HỢP ĐỒNG",
    "CÔNG ĐIỆN", "BẢN GHI NHỚ", "BẢN THỎA THUẬN", "BẢN THOẢ THUẬN", "GIẤY ỦY QUYỀN", "GIẤY UỶ QUYỀN",
    "GIẤY MỜI", "GIẤY GIỚI THIỆU", "GIẤY NGHỈ PHÉP", "PHIẾU GỬI", "PHIẾU CHUYỂN", "PHIẾU BÁO", "THƯ CÔNG",
    "NGHỊ ĐỊNH", "THÔNG TƯ", "PHIẾU TRÌNH", "KẾT LUẬN",
)
# Type name inferred from the code in the document number; CV (official letter) has no type name in the title
_CODE_TYPES = {"KH": "Kế hoạch", "BC": "Báo cáo", "CTr": "Chương trình", "QC": "Quy chế", "KL": "Kết luận",
               "QĐ": "Quyết định", "NQ": "Nghị quyết", "TB": "Thông báo", "TTr": "Tờ trình", "HD": "Hướng dẫn",
               "CT": "Chỉ thị", "QyĐ": "Quy định", "TC": "Thông cáo", "PA": "Phương án", "ĐA": "Đề án",
               "DA": "Dự án", "BB": "Biên bản", "HĐ": "Hợp đồng", "CĐ": "Công điện", "BGN": "Bản ghi nhớ",
               "BTT": "Bản thỏa thuận", "GUQ": "Giấy ủy quyền", "GM": "Giấy mời", "GGT": "Giấy giới thiệu",
               "GNP": "Giấy nghỉ phép", "PG": "Phiếu gửi", "PC": "Phiếu chuyển", "PB": "Phiếu báo"}
_STOP = re.compile(r"^(kính gửi|.{0,30}\bcăn cứ\b|[-+•]\s|[-–—_=*]{3,}|([IVX]+|\d+)\s*[-.)]\s)", re.IGNORECASE)
_STAMP_DIGITS = re.compile(r"^[\d\s/.-]+$")
_UNIT = re.compile(r"(chi bộ|đảng ủy|đảng uỷ)\b", re.IGNORECASE)
# Text leaking in from the arrival stamp and the right column
_NOISE = re.compile(r"^(đến$|lưu hồ sơ|văn bản đến|số\b.*\d|chuyển\s*[.:]|ngày\W*\d+\W*/|đảng cộng sản|cộng h[òo]a|.*ngày\W*\d+\W*tháng)",
                    re.IGNORECASE)


def remove_red(path: str) -> str:
    """Save a copy with red stamps whitened and return its path; black text and blue ink are kept."""
    image = cv2.imread(path)
    if image is None:
        return path
    b, g, r = (image[:, :, i].astype(int) for i in range(3))
    image[(r - g > 30) & (r - b > 15)] = 255
    out = os.path.splitext(path)[0] + "_nored.jpg"
    cv2.imwrite(out, image)
    return out


def vllm_options(prompt: str) -> dict:
    """Penalize repetition when transcribing a whole region so the model does not loop until max_tokens."""
    return {"max_tokens": 600, "repetition_penalty": 1.1} if prompt == TEXT_PROMPT else {}


def check_text(label: str, text: str) -> str:
    """Vintern may invent text when a crop lacks the field, so drop values with the wrong shape."""
    text = (text or "").strip().strip('"').strip()
    ok = {
        "NO": len(text) <= 40 and any(ch.isdigit() for ch in text),
        "ORG": len(text) <= 150 and "CỘNG HÒA" not in text.upper(),
        "DATE": bool(re.search(r"tháng.*năm\s*\d{4}|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{1,2}-\d{1,2}", text, re.IGNORECASE | re.DOTALL)),
        "VV": len(text) <= 400 and "CỘNG HÒA" not in text.upper(),
    }[label]
    return text if ok else ""


def unique_lines(text):
    """Drop empty lines and lines the model repeated."""
    return list(dict.fromkeys(l.strip() for l in (text or "").split("\n") if l.strip()))


def _is_type_line(line):
    up = line.upper()
    return (line.isupper() and up.startswith(DOC_TYPES)) or up in DOC_TYPES \
        or up.startswith(tuple(t + " CỦA" for t in DOC_TYPES))


def extract_title(text):
    """Title starts at the type line, else the V/v line, else right after the document number line."""
    lines = unique_lines(text)
    start = next((i for i, l in enumerate(lines) if _is_type_line(l)), None)
    if start is None:
        start = next((i for i, l in enumerate(lines) if re.match(r"\W*v/v", l, re.IGNORECASE)), None)
    if start is None:
        so = next((i for i, l in enumerate(lines) if re.match(r"số\b.*\d", l, re.IGNORECASE)), None)
        if so is None:
            return ""
        start = so + 1
    title = []
    for line in lines[start:]:
        # A line over 150 characters or ending with a period belongs to the body text
        if title and (_STOP.match(line) or _STAMP_DIGITS.match(line) or len(line) > 150
                      or line.endswith((".", ":", ";")) and len(line) > 100 or len(title) == 5):
            break
        if not (_NOISE.match(line) or _STAMP_DIGITS.match(line) or _STOP.match(line)):
            title.append(line)
    return "\n".join(title)


def extract_org(text):
    """Organization is the lines above the document number line."""
    org = []
    for line in unique_lines(text):
        # Stop at the number line (sometimes read as * 22-CTr ĐU) or at the type line
        if re.match(r"số\b|[*\s]*\d+\s*-\s*\w", line, re.IGNORECASE) or (line.isupper() and line.startswith(DOC_TYPES)):
            break
        if re.search(r"[^\W\d_]", line) and not _NOISE.match(line):
            org.append(line)
    # The issuing unit sits below its parent, so move from that line to the top
    start = max((i for i, l in enumerate(org) if _UNIT.match(l)), default=0)
    return "\n".join(org[start:] + org[:start])


_EXTRACT = {"ORG": extract_org, "VV": extract_title}


def resolve(label, prompt, answer, cleaned, original, org_original, read):
    """Get the field text from the whitened image answer; read again if unusable."""
    for attempt, path in enumerate((cleaned, original)):
        if attempt:
            answer = read(prompt, path)
        kept = check_text(label, _EXTRACT.get(label, str)(answer))
        if not kept and label == "DATE":
            kept = check_text(label, next((l for l in unique_lines(read(TEXT_PROMPT, path)) if "tháng" in l), ""))
        if label == "NO" and "-" not in kept:
            seen = (l for p in (path, org_original) if p for l in unique_lines(read(TEXT_PROMPT, p)))
            line = next((l for l in seen if re.match(r"số\b.*-", l, re.IGNORECASE)), "")
            kept = check_text(label, line) or line or kept
        if kept:
            break
    return kept


def fix_number(number):
    """Normalize the number, for example 22-CTrĐU becomes 22-CTr/ĐU."""
    number = re.sub(r"\s*([-/])\s*", r"\1", number.strip())
    return re.sub(r"(?<=-)([A-Z][A-Za-z]{0,3}?)\s?(ĐU|TU|CB|HU)$", r"\1/\2", number)


def add_type(title, number):
    """The model often misses or misreads the type line, so restore it from the number code."""
    # Party numbers look like 22-CTr/ĐU and government ones like 15/QĐ-BNV: the type code follows the first - or /
    code = re.search(r"[-/]\s*([A-ZĐ][A-Za-zĐđ]*)", number or "")
    name = _CODE_TYPES.get(code.group(1)) if code else None
    if not title or not name or title.upper().startswith(name.upper()):
        return title
    first, _, rest = title.partition("\n")
    if first.upper().startswith(DOC_TYPES):
        wrong = next(t for t in DOC_TYPES if first.upper().startswith(t))
        first = first[len(wrong):].strip()
    return "\n".join(x for x in (name.upper(), first, rest) if x)


def capitalize_places(text):
    """Capitalize province and district names of two or more words left in lowercase."""
    words, names = text.split(), _moc_dia_danh()
    keys = [_moc_key(w) for w in words]
    for i in range(len(words)):
        for j in range(min(len(words), i + 4), i + 1, -1):
            if all(keys[i:j]) and " ".join(keys[i:j]) in names:
                words[i:j] = [w[:1].upper() + w[1:] for w in words[i:j]]
                break
    return " ".join(words)


def finalize(label, text, number=""):
    """Post-process extracted text after ProtonX; number is used to infer the document type for VV."""
    if not text:
        return ""
    if label == "NO":
        result = fix_number(re.sub(r"^\s*số\b[\s.:…]*", "", text, flags=re.IGNORECASE))
        return result if re.search(r"[-/]", result) else ""
    if label == "ORG":
        text = fix_place_names(text)
        if not _UNIT.match(text):
            text = dua_don_vi_len_truoc(text)
        return capitalize_places(chuan_hoa_tac_gia(text))
    if label == "VV":
        return normalize_summary_case(add_type(text, number).replace("\n", " ").strip())
    return text
