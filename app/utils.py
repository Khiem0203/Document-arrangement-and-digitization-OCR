import os
import boto3
import pdf2image
import requests
import time
import logging
from urllib.parse import urlparse

import psycopg2
from PyPDF2 import PdfReader
import cv2
import numpy as np
import multiprocessing


logger = logging.getLogger(__name__)

ENABLE_CAPITALIZATION_RULES = os.getenv("ENABLE_CAPITALIZATION_RULES", "true").strip().lower() in ("1", "true", "yes")
ENABLE_SPELL_FIX = os.getenv("ENABLE_SPELL_FIX", "true").strip().lower() in ("1", "true", "yes")
# ProtonX settings
ENABLE_ML_SPELL_FIX = os.getenv("ENABLE_ML_SPELL_FIX", "true").strip().lower() in ("1", "true", "yes")
SPELLFIX_API_URL = os.getenv("SPELLFIX_API_URL", "http://localhost:8006/spellfix/correct")
def _env_float(name: str, default: float) -> float:
    """Read a float from .env, using the default if malformed."""
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning(f"Invalid {name}={os.getenv(name)!r}, using default {default}")
        return default


SPELLFIX_TIMEOUT = _env_float("SPELLFIX_TIMEOUT", 60.0)
SPELLFIX_LABELS = {l.strip().upper() for l in os.getenv("SPELLFIX_LABELS", "ORG,VV,THELOAI,SENDTO").split(",") if l.strip()}

import unicodedata

def get_template_name(CustomerID, ConfigTemplateID, logger):
    try:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            database=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PW")
        )
        cursor = conn.cursor()
        query = """
        SELECT s.name FROM sampleconfigdocuments s
        WHERE s.id = %s AND s.companyid = %s AND s.status != 99
        LIMIT 1;
        """
        cursor.execute(query, (ConfigTemplateID, CustomerID))
        row = cursor.fetchone()
        
        template_name = row[0] if row else ""
        logger.info(f"DB query for ({CustomerID}, {ConfigTemplateID}) found template name: '{template_name}'")

        cursor.close()
        conn.close()
        return template_name

    except Exception as e:
        logger.error(f"Error loading template name from database: {e}")
        return ""


def download_from_s3(s3_url: str, local_path: str, access_key: str, secret_key: str, endpoint: str) -> tuple[str, str]:
    """Download a file from S3 or MinIO."""
    try:
        s3_config = {
            'endpoint_url': endpoint,
            'aws_access_key_id': access_key,
            'aws_secret_access_key': secret_key,
            'region_name': os.getenv("S3_REGION", "us-east-1"),
            'use_ssl': os.getenv("S3_SSL", "False").lower() in ('true', '1', 't'),
        }
        
        s3_client = boto3.client('s3', **s3_config)
        
        parsed_url = urlparse(s3_url)
        if parsed_url.scheme != 's3':
            raise ValueError(f"Not an S3 URL: {s3_url}")
        
        bucket = parsed_url.netloc
        key = parsed_url.path.lstrip('/')
        
        logger.info(f"Downloading from bucket: {bucket}, key: {key}")
        response = s3_client.get_object(Bucket=bucket, Key=key)
        content_type = response.get('ContentType', 'application/octet-stream')
        
        os.makedirs(local_path, exist_ok=True)
        
        file_name = os.path.basename(key)
        file_path = os.path.join(local_path, file_name)
        
        with open(file_path, 'wb') as f:
            f.write(response['Body'].read())
            
        logger.info(f"File downloaded successfully to {file_path}")
        return file_path, content_type
    except Exception as e:
        logger.error(f"Error downloading file from S3: {e}", exc_info=True)
        raise

def convertPDFImage(pdf_file_path: str, output_folder: str) -> list[str]:
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    try:
        # Write pages straight to disk to save RAM
        rendered = pdf2image.convert_from_path(
            pdf_file_path, dpi=100, thread_count=min(4, multiprocessing.cpu_count()),
            output_folder=output_folder, paths_only=True,
            fmt="jpeg", jpegopt={"quality": 85, "optimize": True},
        )
        image_paths = []
        for i, path in enumerate(rendered):
            image_path = os.path.join(output_folder, f"page_{i+1}.jpg")
            os.replace(path, image_path)
            image_paths.append(image_path)
        return image_paths
    except Exception as e:
        raise


def get_pdf_metadata(pdf_path: str) -> dict:
    """Read PDF metadata."""
    try:
        reader = PdfReader(pdf_path)
        metadata = reader.metadata
        logger.info(f"Extracted metadata from {pdf_path}: {metadata}")
        return metadata
    except Exception as e:
        logger.error(f"Error extracting metadata from PDF {pdf_path}: {e}")
        return {}


def find_skew(gray, delta=0.2, limit=5):
    """Find the skew angle of an image."""
    angles = np.arange(-limit, limit + delta, delta)
    scores = []

    h, w = gray.shape
    center = (w // 2, h // 2)

    for angle in angles:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        projection = np.sum(rotated, axis=1)

        score = np.var(projection)
        scores.append(score)

    best_angle = angles[np.argmax(scores)]
    return best_angle


def deskew(image):
    """Deskew an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = find_skew(gray)

    print("Detected skew angle:", angle)

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def send_webhook_sync(url: str, data: dict):
    logger.info(f"Sending webhook to {url}")
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url, json=data, headers={"Content-Type": "application/json"}, timeout=30.0
            )
            response.raise_for_status()
            logger.info(f"Webhook sent successfully to {url}, status: {response.status_code}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Attempt {attempt + 1} failed sending webhook to {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    logger.error(f"Failed to send webhook to {url} after {max_retries} attempts.")
    return False


def is_box_in_top_left(x1, y1, x2, y2, image_width, image_height, ratio=0.5):
    region_w = image_width * ratio
    region_h = image_height * ratio
    return x2 <= region_w and y2 <= region_h


# Spelling and capitalization dictionary
import json
import re as _re
from pathlib import Path as _Path
import openpyxl as _openpyxl

_SPELLCHECK_DIR = _Path(__file__).parent / 'spellcheck_data'
_SPELL_DICT_PATH = _SPELLCHECK_DIR / 'spell_dict.xlsx'
_DVHC_PATH = _SPELLCHECK_DIR / 'dvhc_2021.json'
_spell_cache: list | None = None
_spell_mtime: float = 0.0

# Spelling correction logs: one file per source in logs/spellfix/
_SPELL_LOG_DIR = _Path(__file__).resolve().parent.parent / 'logs' / 'spellfix'


def _change_logger(name: str, prefix: str) -> logging.Logger:
    """Spelling logger, one file per day."""
    lg = logging.getLogger(name)
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        lg.propagate = False
        try:
            from datetime import datetime as _dt
            _SPELL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(_SPELL_LOG_DIR / f"{prefix}_{_dt.now():%Y%m%d}.log", encoding='utf-8')
            handler.setFormatter(logging.Formatter('[%(asctime)s] [pid %(process)d] %(levelname)s %(message)s'))
            lg.addHandler(handler)
        except Exception as e:
            # Ignore log write failures
            logger.warning(f"Cannot create spellfix log file {prefix} in {_SPELL_LOG_DIR}: {e}")
            lg.addHandler(logging.NullHandler())
    return lg


protonx_log = _change_logger('spellfix.protonx', 'protonx_changes')
dictionary_log = _change_logger('spellfix.dictionary', 'dictionary_changes')


def _task_tag() -> str:
    """Get the task id to match against logs."""
    try:
        from celery import current_task
        if current_task and current_task.request.id:
            return f"task={current_task.request.id}"
    except Exception:
        pass
    return "task=api"


def _word_changes(before: str, after: str) -> str:
    """List the changed phrases."""
    import difflib
    a, b = before.split(), after.split()
    pairs = [f"{' '.join(a[i1:i2])!r}->{' '.join(b[j1:j2])!r}"
             for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
             if tag != 'equal']
    return '; '.join(pairs)


def log_protonx_change(label: str, before: str, after: str) -> None:
    try:
        protonx_log.info(f"{_task_tag()} [{label}] {before!r} -> {after!r} | changes: {_word_changes(before, after)}")
    except Exception as e:
        logger.warning(f"Cannot log ProtonX change: {e}")


def _match_word_case(src: str, word: str) -> str:
    letters = [c for c in src if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return word.upper()
    if src and src[0].isupper():
        return word[:1].upper() + word[1:].lower()
    return word.lower()


def _match_case(matched: str, correct: str) -> str:
    """Keep the matched text casing (used when capitalization rules are off)."""
    src_words, dst_words = matched.split(), correct.split()
    if len(src_words) == len(dst_words):
        return ' '.join(_match_word_case(s, d) for s, d in zip(src_words, dst_words))
    return _match_word_case(matched, correct)


def _make_replacer(correct: str):
    """If correct has capitals use it as is; otherwise keep the first letter casing."""
    has_upper = any(c.isupper() and c.isalpha() for c in correct)

    def _rep(m: _re.Match) -> str:
        if not ENABLE_CAPITALIZATION_RULES:
            return _match_case(m.group(0), correct)
        if has_upper:
            return correct
        matched = m.group(0)
        if matched and matched[0].isupper() and correct:
            return correct[0].upper() + correct[1:]
        return correct

    return _rep


def _load_spell_dict() -> list:
    global _spell_cache, _spell_mtime
    try:
        mtime = _SPELL_DICT_PATH.stat().st_mtime
    except FileNotFoundError:
        return []
    if _spell_cache is not None and mtime == _spell_mtime:
        return _spell_cache
    entries = []
    wb = _openpyxl.load_workbook(_SPELL_DICT_PATH, read_only=True, data_only=True)
    ws = wb.active
    first = True
    for row in ws.iter_rows(values_only=True):
        if first:
            first = False
            continue
        if not row or len(row) < 2:
            continue
        wrong = str(row[0]).strip() if row[0] is not None else ''
        correct = str(row[1]).strip() if row[1] is not None else ''
        if not wrong or not correct or wrong.startswith('#'):
            continue
        pat = _re.compile(r'(?<!\w)' + _re.escape(wrong) + r'(?!\w)',
                          _re.IGNORECASE | _re.UNICODE)
        entries.append((pat, _make_replacer(correct)))
    wb.close()
    _spell_cache = entries
    _spell_mtime = mtime
    return entries


# ProtonX state of this process
_spellfix_available = None


def spellfix_health_url() -> str:
    from urllib.parse import urlparse
    p = urlparse(SPELLFIX_API_URL)
    return os.getenv("SPELLFIX_HEALTH_URL", f"{p.scheme}://{p.netloc}/health")


def check_spellfix(force: bool = False) -> bool:
    """Check the ProtonX service once and remember the result for this process."""
    global _spellfix_available
    if not ENABLE_ML_SPELL_FIX:
        _spellfix_available = False
        return False
    if _spellfix_available is not None and not force:
        return _spellfix_available
    url = SPELLFIX_API_URL
    try:
        url = spellfix_health_url()
        response = requests.get(url, timeout=_env_float("SPELLFIX_HEALTH_TIMEOUT", 3.0))
        response.raise_for_status()
        _spellfix_available = True
        msg = f"ProtonX spellfix [OK] {url} -> flow: OCR -> ProtonX -> rules"
        logger.info(msg)
        protonx_log.info(msg)
    except Exception as e:
        _spellfix_available = False
        msg = f"ProtonX spellfix [FAIL] {url} ({e}) -> ProtonX bypassed, flow: OCR -> rules"
        logger.warning(msg)
        protonx_log.warning(msg)
    return _spellfix_available


def ml_spell_fix(texts: list) -> list:
    """Send texts to ProtonX; return them unchanged if the service is down or fails."""
    global _spellfix_available
    if not texts or not check_spellfix():
        return texts
    try:
        response = requests.post(SPELLFIX_API_URL, json={"texts": texts}, timeout=SPELLFIX_TIMEOUT)
        response.raise_for_status()
        fixed = response.json().get("texts", [])
        if not isinstance(fixed, list) or len(fixed) != len(texts):
            raise ValueError(f"expected a list of {len(texts)} texts, got {fixed!r:.200}")
        if not all(isinstance(t, str) for t in fixed):
            raise ValueError(f"response contains non-string items: {fixed!r:.200}")
        return fixed
    except Exception as e:
        _spellfix_available = False
        msg = f"{_task_tag()} ProtonX spellfix failed ({e}) -> ProtonX bypassed for this process until restart, using rules only"
        logger.error(msg)
        protonx_log.error(msg)
        return texts


def fix_spelling(text: str, label: str = "") -> str:
    if not text or not ENABLE_SPELL_FIX:
        return text
    original, applied = text, []
    for pat, replacer in _load_spell_dict():
        def _record(m, replacer=replacer):
            new = replacer(m)
            if new != m.group(0):
                applied.append(f"{m.group(0)!r}->{new!r}")
            return new
        text = pat.sub(_record, text)
    if applied:
        dictionary_log.info(f"{_task_tag()} [{label or '-'}] {original!r} -> {text!r} | entries: {'; '.join(applied)}")
    return fix_place_names(text)


# Place name spelling correction

_UNIT_LEVELS = {
    'tỉnh': ('P',), 'thành phố': ('P', 'D'), 'tp': ('P', 'D'),
    'quận': ('D',), 'huyện': ('D',), 'thị xã': ('D',),
    'xã': ('W',), 'phường': ('W',), 'thị trấn': ('W',),
}
_UNIT_RE = _re.compile(
    r'(?<!\w)(thành phố|thị xã|thị trấn|tỉnh|tp\.?|quận|huyện|xã|phường)(?!\w)',
    _re.IGNORECASE | _re.UNICODE,
)
_NAME_WORD_RE = _re.compile(r'[ \t]+(?:[-–][ \t]+)?([^\W_]+)', _re.UNICODE)
_MAX_NAME_WORDS = 5

_OLD_TONE_RE = _re.compile(r'([oOuU])([àáảãạèéẻẽẹỳýỷỹỵ])(?!\w)', _re.UNICODE)
_TONE_SHIFT = dict(zip('àáảãạèéẻẽẹỳýỷỹỵ', 'aaaaaeeeeeyyyyy'))
_TONE_ON_O = dict(zip('àáảãạèéẻẽẹ', 'òóỏõọòóỏõọ'))
_TONE_ON_U = dict(zip('ỳýỷỹỵ', 'ùúủũụ'))

_dvhc_index: dict | None = None


def _tone_key(s: str) -> str:
    """Normalize NFC, lowercase and old-style tone placement for comparison."""
    s = unicodedata.normalize('NFC', s).lower()

    def _shift(m: _re.Match) -> str:
        v, t = m.group(1).lower(), m.group(2)
        if v == 'o' and t in _TONE_ON_O:
            return _TONE_ON_O[t] + _TONE_SHIFT[t]
        if v == 'u' and t in _TONE_ON_U:
            return _TONE_ON_U[t] + _TONE_SHIFT[t]
        return m.group(0)

    return _OLD_TONE_RE.sub(_shift, s)


def _skeleton(s: str, fold_ln: bool = False) -> str:
    s = unicodedata.normalize('NFD', s.lower().replace('đ', 'd'))
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    s = ' '.join(_re.sub(r'[^\w\s]', ' ', s).split())
    return s.replace('l', 'n') if fold_ln else s


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _load_dvhc_index() -> dict:
    """Index by level and skeleton, plus an l/n folded version."""
    global _dvhc_index
    if _dvhc_index is not None:
        return _dvhc_index
    exact, folded = {}, {}

    def _add(level, name, prov, dist):
        if len(name.split()) < 2:
            return
        entry = (name, prov, dist, level)
        exact.setdefault((level, _skeleton(name)), []).append(entry)
        folded.setdefault((level, _skeleton(name, True)), []).append(entry)

    try:
        with open(_DVHC_PATH, encoding='utf-8') as fh:
            data = json.load(fh)
    except FileNotFoundError:
        logger.warning(f"Không tìm thấy danh mục ĐVHC: {_DVHC_PATH}")
        data = []
    for p in data:
        _add('P', p['name'], p['name'], None)
        for d in p.get('districts', []):
            _add('D', d['name'], p['name'], d['name'])
            for w in d.get('wards', []):
                _add('W', w['name'], p['name'], d['name'])
    _dvhc_index = {'exact': exact, 'folded': folded}
    return _dvhc_index


def _place_candidates(levels, observed: str) -> list:
    idx = _load_dvhc_index()
    for table, fold in (('exact', False), ('folded', True)):
        sk = _skeleton(observed, fold)
        found = [e for lv in levels for e in idx[table].get((lv, sk), [])]
        if found:
            return found
    return []


def _pick_place(observed: str, cands: list, provinces: set, districts: set):
    obs = _tone_key(observed)
    in_ctx = [c for c in cands if c[2] in districts] or [c for c in cands if c[1] in provinces]
    pool = in_ctx or cands
    for c in pool:
        if _tone_key(c[0]) == obs:
            return c
    ranked = sorted({_tone_key(c[0]): c for c in pool}.values(),
                    key=lambda c: _edit_distance(obs, _tone_key(c[0])))
    if len(ranked) > 1 and (_edit_distance(obs, _tone_key(ranked[0][0]))
                            == _edit_distance(obs, _tone_key(ranked[1][0]))):
        return None
    return ranked[0] if ranked else None


def _place_case(observed: str, name: str) -> str:
    letters = [c for c in observed if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return name.upper()
    if ENABLE_CAPITALIZATION_RULES:
        return name
    return _match_case(observed, name)


def fix_place_names(text: str) -> str:
    """Fix OCR errors in place names that follow an administrative keyword."""
    if not text or not ENABLE_SPELL_FIX:
        return text
    found = []
    for m in _UNIT_RE.finditer(text):
        levels = _UNIT_LEVELS[m.group(1).lower().rstrip('.')]
        spans, pos = [], m.end()
        while len(spans) < _MAX_NAME_WORDS:
            w = _NAME_WORD_RE.match(text, pos)
            if not w:
                break
            spans.append(w.span(1))
            pos = w.end()
        for k in range(len(spans), 1, -1):
            start, end = spans[0][0], spans[k - 1][1]
            cands = _place_candidates(levels, text[start:end])
            if cands:
                found.append((start, end, text[start:end], cands))
                break

    # Fix province first, then district, then commune
    provinces, districts, picks = set(), set(), {}
    for rank in ('P', 'D', 'W'):
        for item in found:
            start, end, observed, cands = item
            if start in picks or not any(c[3] == rank for c in cands):
                continue
            pick = _pick_place(observed, [c for c in cands if c[3] == rank],
                               provinces, districts)
            if pick:
                picks[start] = (end, observed, pick)
                provinces.add(pick[1])
                if pick[2]:
                    districts.add(pick[2])

    for start in sorted(picks, reverse=True):
        end, observed, (name, *_) = picks[start]
        text = text[:start] + _place_case(observed, name) + text[end:]
    return text


# Abbreviation normalization

_ABBREV_PATTERNS = [
    (_re.compile(r'Hội\s+đồng\s+nhân\s+dân', _re.IGNORECASE | _re.UNICODE), 'HĐND'),
    (_re.compile(r'HỘI\s+ĐỒNG\s+NHÂN\s+DÂN', _re.UNICODE), 'HĐND'),
    (_re.compile(r'Ủy\s+ban\s+nhân\s+dân', _re.IGNORECASE | _re.UNICODE), 'UBND'),
    (_re.compile(r'ỦY\s+BAN\s+NHÂN\s+DÂN', _re.UNICODE), 'UBND'),
    (_re.compile(r'\bubnd\b', _re.IGNORECASE | _re.UNICODE), 'UBND'),
    (_re.compile(r'\bhđnd\b', _re.IGNORECASE | _re.UNICODE), 'HĐND'),
    (_re.compile(r'về\s+việc', _re.IGNORECASE | _re.UNICODE), 'v/v'),
]


def normalize_abbrevs(text: str) -> str:
    for pattern, replacement in _ABBREV_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def sentence_case(text: str) -> str:
    """Lowercase everything, then capitalize the first letter."""
    if not text or not ENABLE_CAPITALIZATION_RULES:
        return text
    s = text.lower()
    return s[0].upper() + s[1:]


_ADMIN_UNIT_RE = _re.compile(
    r'\b(thôn|xóm|xã|phường|quận|huyện|tỉnh|thành phố|thị xã|thị trấn)\s+([^\n,;.(]+)',
    _re.IGNORECASE | _re.UNICODE,
)


_ADMIN_KEYWORD_RE = _re.compile(
    r'(?<!\w)(thành phố|thị xã|thị trấn|thôn|xóm|xã|phường|quận|huyện|tỉnh)(?!\w)',
    _re.IGNORECASE | _re.UNICODE,
)
# Words that cannot be part of a place name stop capitalization
_NOT_PLACE_WORDS = {
    'từ', 'đến', 'tới', 'năm', 'tháng', 'ngày', 'quý', 'về', 'và', 'hoặc', 'của', 'các', 'những', 'trong',
    'theo', 'tại', 'với', 'cho', 'để', 'trên', 'dưới', 'số', 'đã', 'đang', 'sẽ', 'là', 'có', 'không', 'này',
    'đó', 'kia', 'nói', 'khác', 'trực', 'thuộc', 'nhiệm', 'kỳ', 'giai', 'đoạn', 'v/v', 'vv', 'hội',
}
_MAX_FALLBACK_NAME_WORDS = 2


def _cap_word(w: str) -> str:
    return w[:1].upper() + w[1:]


def capitalize_after_admin_units(text: str) -> str:
    """Capitalize place names after an administrative keyword."""
    if not text or not ENABLE_CAPITALIZATION_RULES:
        return text
    spans_to_cap = []
    for m in _ADMIN_KEYWORD_RE.finditer(text):
        unit = m.group(1).lower()
        words, pos = [], m.end()
        while len(words) < _MAX_NAME_WORDS:
            w = _NAME_WORD_RE.match(text, pos)
            if not w:
                break
            words.append(w.span(1))
            pos = w.end()
        if words and text[words[0][0]:words[0][1]].lower() in ('ủy', 'uỷ'):
            words = words[1:]
        if not words:
            continue
        # Match the administrative unit list
        levels = _UNIT_LEVELS.get(unit)
        n_name = 0
        if levels:
            for k in range(len(words), 1, -1):
                if _place_candidates(levels, text[words[0][0]:words[k - 1][1]]):
                    n_name = k
                    break
        # If not listed, take at most 2 words
        if not n_name:
            for s, e in words[:_MAX_FALLBACK_NAME_WORDS]:
                token = text[s:e]
                if token.lower() in _NOT_PLACE_WORDS or token.isdigit():
                    break
                n_name += 1
        spans_to_cap.extend(words[:n_name])
    if not spans_to_cap:
        return text
    out, last = [], 0
    for s, e in sorted(set(spans_to_cap)):
        out.append(text[last:s])
        out.append(_cap_word(text[s:e]))
        last = e
    out.append(text[last:])
    return ''.join(out)


# Normalize summary capitalization
_SUMMARY_KEEP_UPPER = {
    'ubnd', 'hđnd', 'mttq', 'đcsvn', 'bch', 'tw', 'ttxvn', 'bhxh', 'bhyt', 'thpt', 'thcs', 'gdđt', 'gd&đt',
    'khcn', 'lđtbxh', 'lđ-tb&xh', 'ubmttq', 'đtn', 'tncs', 'hcm', 'qđ', 'nq', 'ct', 'tb', 'bc', 'kh',
}
_VN_VOWELS = set('aeiouy')
_ROMAN_RE = _re.compile(r'^[IVXLCDM]+$')
_ROMAN_PREFIX = {'thứ', 'khóa', 'khoá', 'lần', 'kỳ', 'phần', 'chương', 'mục', 'đại', 'hội'}


def _is_abbreviation(token: str) -> bool:
    """Abbreviations and codes stay uppercase: digits, code separators, no vowels, or listed."""
    core = token.strip('.,;:()[]"\'“”')
    if not core:
        return False
    if any(c.isdigit() for c in core) or any(c in core[1:-1] for c in '-/.&'):
        return True
    low = core.lower()
    if low in _SUMMARY_KEEP_UPPER or low in _ABBR:
        return True
    base = unicodedata.normalize('NFD', low.replace('đ', 'd'))
    return not any(c in _VN_VOWELS for c in base if unicodedata.category(c) != 'Mn')


def normalize_summary_case(text: str, label: str = 'VV') -> str:
    """Convert an all-uppercase summary to normal case."""
    if not text or not ENABLE_CAPITALIZATION_RULES:
        return text
    letters = [c for c in text if c.isalpha()]
    tokens = text.split()
    if sum(1 for w in tokens if any(c.isalpha() for c in w)) < 2:
        return text
    mostly_caps = sum(c.isupper() for c in letters) / max(len(letters), 1) >= 0.6

    lowerable, prev = [], ''
    for w in tokens:
        core = w.strip('.,;:()[]"\'“”')
        is_caps = bool(core) and any(c.isalpha() for c in core) and all(c.isupper() for c in core if c.isalpha())
        roman = bool(_ROMAN_RE.match(core)) and prev in _ROMAN_PREFIX
        lowerable.append(is_caps and core.lower() != 'v/v' and not roman and not _is_abbreviation(w))
        prev = core.lower()

    if not mostly_caps:
        keep = [False] * len(tokens)
        i = 0
        while i < len(tokens):
            j = i
            while j < len(tokens) and lowerable[j]:
                j += 1
            if j - i >= 2:
                keep[i:j] = [True] * (j - i)
            i = max(j, i + 1)
        lowerable = keep
        if not any(lowerable):
            return text

    out = []
    for w, low in zip(tokens, lowerable):
        core = w.strip('.,;:()[]"\'“”')
        if core.lower() == 'v/v':
            w = w.replace(core, 'v/v')
        elif low:
            w = w.lower()
        out.append(w)
    return capitalize_after_admin_units(fix_spelling(' '.join(out), label=label))


# Author name normalization
_GEO   = {'tỉnh','thành phố','tp','quận','huyện','thị xã','thị trấn','xã','phường','thôn','thành ủy','thành uỷ'}
_PHR   = {'sở','phòng','ban','chi cục','cục','tổng cục','vụ','viện','trung tâm',
          'văn phòng','trường','bệnh viện','công ty','tập đoàn','chi nhánh','đội',
          'hội đồng','ủy ban','ban quản lý','tổ'}
_ORG   = {'nhà nước','chính phủ','quốc hội','bộ','thứ','cơ quan'}
_LEGAL = {'tnhh','cổ phần','hợp danh','tư nhân','một thành viên'}
_ABBR  = {
    'ubnd', 'hđnd', 'tnhh', 'cp', 'tnhh-mtv', 'bql', 'ban ql',
    # Portals and information systems
    'ttđt', 'ttcntt', 'cntt',
    # Organizations and agencies
    'tctk', 'tcthn', 'tct', 'bca', 'bqp', 'bnn', 'btnmt', 'bgddt', 'bgtvt',
    'byt', 'bld', 'bkhdt', 'btc', 'btp', 'bvhttdl', 'btttt', 'bkhcn',
    'bxd', 'bcvt', 'bng', 'bct', 'bts',
    # Other organizations
    'vpcp', 'vp', 'pvn', 'evn', 'vnpt', 'viettel',
    'hđqt', 'hđtv', 'ban bql',
}
_GUARD = {'và','or','&'}
_CONJ  = {'và','hoặc','or','&','-','–'}

_COMPOUNDS = [
    ('chi cục', 'chi~cục'), ('tổng cục', 'tổng~cục'), ('thành phố', 'thành~phố'),
    ('thị xã', 'thị~xã'), ('thị trấn', 'thị~trấn'), ('thành ủy', 'thành~ủy'), ('thành uỷ', 'thành~uỷ'), ('ban quản lý', 'ban~quản~lý'),
    ('trung tâm', 'trung~tâm'), ('văn phòng', 'văn~phòng'), ('bệnh viện', 'bệnh~viện'),
    ('hội đồng', 'hội~đồng'), ('ủy ban', 'ủy~ban'), ('chi nhánh', 'chi~nhánh'),
    ('một thành viên', 'một~thành~viên'), ('tập đoàn', 'tập~đoàn'),
    ('chính phủ', 'chính~phủ'), ('quốc hội', 'quốc~hội'), ('nhà nước', 'nhà~nước'),
    ('cơ quan', 'cơ~quan'), ('tổ chức', 'tổ~chức'),
]

_ALREADY_UPPER_RE = _re.compile(r'^[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]{2,}', _re.UNICODE)
_STARTS_UPPER_RE  = _re.compile(r'^[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]', _re.UNICODE)


def _vn_hoa_dau(s: str) -> str:
    if not s:
        return s
    return s[0].upper() + s[1:]


_VN_TEN_RIENG = [
    (_re.compile(r'(?<!\w)ha noi(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Hà Nội'),
    (_re.compile(r'(?<!\w)ho chi minh(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Hồ Chí Minh'),
    (_re.compile(r'(?<!\w)da nang(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Đà Nẵng'),
    (_re.compile(r'(?<!\w)hai phong(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Hải Phòng'),
    (_re.compile(r'(?<!\w)can tho(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Cần Thơ'),
    (_re.compile(r'(?<!\w)đak lak(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Đắk Lắk'),
    (_re.compile(r'(?<!\w)đăk lăk(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Đắk Lắk'),
    (_re.compile(r'(?<!\w)lang son(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Lạng Sơn'),
    (_re.compile(r'(?<!\w)ninh thuan(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Ninh Thuận'),
    (_re.compile(r'(?<!\w)binh duong(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Bình Dương'),
    (_re.compile(r'(?<!\w)khanh hoa(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Khánh Hòa'),
    (_re.compile(r'(?<!\w)quang nam(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Quảng Nam'),
    (_re.compile(r'(?<!\w)thua thien hue(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Thừa Thiên Huế'),
    (_re.compile(r'(?<!\w)lam dong(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Lâm Đồng'),
    (_re.compile(r'(?<!\w)dong nai(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Đồng Nai'),
    (_re.compile(r'(?<!\w)dong thap(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Đồng Tháp'),
    (_re.compile(r'(?<!\w)tien giang(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Tiền Giang'),
    (_re.compile(r'(?<!\w)vung tau(?!\w)', _re.IGNORECASE | _re.UNICODE), 'Vũng Tàu'),
]


def _vn_ten_rieng(s: str) -> str:
    for pat, repl in _VN_TEN_RIENG:
        s = pat.sub(repl, s)
    return s


# Move the issuing unit before its parent agency
_CAP_TREN_RE = _re.compile(
    r'(tỉnh ủy|thành ủy|huyện ủy|quận ủy|thị ủy|đảng bộ|đảng ủy|'
    r'ủy ban nhân dân|ubnd|hội đồng nhân dân|hđnd)(?!\w)'
)
_moc_cache: set | None = None


def _moc_key(s: str) -> str:
    return ' '.join(_re.sub(r'[^\w\s]', ' ', _tone_key(s)).split())


def _moc_dia_danh() -> set:
    """Province and district names of 2 or more syllables; communes excluded to avoid false matches."""
    global _moc_cache
    if _moc_cache is None:
        data = json.loads(_DVHC_PATH.read_text(encoding='utf-8'))
        names = {_moc_key(x['name']) for p in data for x in [p, *p['districts']]}
        _moc_cache = {n for n in names if ' ' in n}
    return _moc_cache


def dua_don_vi_len_truoc(text: str) -> str:
    """Reorder so the unit comes first, for example Văn phòng Tỉnh ủy Thái Bình."""
    if not text or not _CAP_TREN_RE.match(_moc_key(text)):
        return text
    words = text.split()
    keys = [_moc_key(w) for w in words]
    names = _moc_dia_danh()
    for i in range(len(words)):
        for j in range(min(len(words), i + 5), i, -1):
            if ' '.join(k for k in keys[i:j] if k) in names:
                return ' '.join(words[j:] + words[:j])
    return text


def chuan_hoa_tac_gia(text: str) -> str:
    """Normalize author or issuing agency names, ported from SQL chuan_hoa_tac_gia."""
    if not text or not ENABLE_CAPITALIZATION_RULES:
        return text
    s = _re.sub(r'\s+', ' ', text.replace('\n', ' ')).strip()
    if not s:
        return s

    s = s.lower()
    s = _re.sub(r'(ủy|uỷ)\s+ban\s+nhân\s+dân', 'UBND', s)
    s = _re.sub(r'hội\s+đồng\s+nhân\s+dân',     'HĐND', s)

    for src, dst in _COMPOUNDS:
        s = s.replace(src, dst)

    parts = [w for w in s.split(' ') if w]
    n     = len(parts)
    outp  = []
    mode  = 'low'
    cap   = False
    tcnt  = 0
    prev_k = ''

    for w in parts:
        k = w.strip('.,;:()[]"\'-')
        k_raw = k.replace('~', ' ')

        if _ALREADY_UPPER_RE.match(w):
            outp.append(w)
            mode = 'low'

        elif k_raw in _ABBR:
            outp.append(w.upper())
            if mode != 'phrase':
                mode = 'low'; cap = False

        elif k_raw == 'tp':
            outp.append('TP')
            mode = 'title'; cap = False; tcnt = 0

        elif k_raw in _LEGAL:
            outp.append(w)
            mode = 'phrase'; cap = True

        elif k_raw in _GEO:
            # Administrative level words are lowercase
            outp.append(w)
            mode = 'title'; cap = False; tcnt = 0

        elif k_raw in _ORG:
            outp.append(_vn_hoa_dau(w) if (mode == 'phrase' and cap) else w)
            mode = 'low'; cap = False

        elif k_raw in _PHR:
            outp.append(w if prev_k in _GUARD else _vn_hoa_dau(w))
            mode = 'phrase'; cap = True

        elif k_raw in _CONJ or k_raw == ',':
            outp.append(w)
            if mode == 'phrase':
                cap = True

        elif mode == 'title' and tcnt == 0 and k_raw in ('ủy', 'uỷ'):
            outp.append(w)

        elif mode == 'title' and tcnt < 4:
            outp.append(_vn_hoa_dau(w))
            tcnt += 1

        elif mode == 'phrase' and cap:
            outp.append(_vn_hoa_dau(w))
            cap = False

        else:
            if mode == 'title':
                mode = 'low'
            outp.append(w)

        if mode == 'phrase' and n <= 12 and w and w[-1] in ',-–/':
            cap = True

        prev_k = k

    s = ' '.join(outp).replace('~', ' ')
    if s and not _STARTS_UPPER_RE.match(s):
        s = _vn_hoa_dau(s)
    return _vn_ten_rieng(s)
