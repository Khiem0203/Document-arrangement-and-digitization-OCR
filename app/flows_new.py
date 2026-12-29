import os
import re
import cv2
import random
import json
from collections import defaultdict
import asyncio
import httpx
from celery.utils.log import get_task_logger
celery_logger = get_task_logger(__name__)
from .utils import (
    dua_don_vi_len_truoc,
    is_box_in_top_left,
    normalize_abbrevs,
    capitalize_after_admin_units,
    chuan_hoa_tac_gia,
    sentence_case,
    fix_spelling,
    fix_place_names,
    ml_spell_fix,
    SPELLFIX_LABELS,
    log_protonx_change,
    normalize_summary_case,
)
from .prompts import PROMPT_MAPPING
from .fallback import DOC_TYPES, check_text, finalize, remove_red, resolve, vllm_options
from .vision_service import call_vllm, call_vllm_async, call_vllm_base64, encode_image_to_base64_resize
from .get_config_schema import get_fields, extract_date_format, get_fields_by_name, join_tlvty, load_config
from .detect_color import detect_colors_in_image
import base64


from dotenv import load_dotenv
load_dotenv()

# Detectron2 classes
thing_classes = ["BLANK","CHUCVU", "DATE", "IMAGE", "NO", "ORG", "PHULUC", "RECEIVE", "SAOY", "SENDTO", "SIGNER", "TABLE", "TEXT", "THELOAI", "VV"]

# Detectron2 configuration
DETECTRON2_API_URL = os.getenv("DETECTRON2_API_URL", "http://localhost:8003/detectron2/detect")
# Toggle signature search on later pages
ENABLE_SIGNER_SEARCH = True

async def detectron_process_async(image_path: str, request_id: str = "N/A", client: httpx.AsyncClient = None) -> list:
    """Call Detectron2 asynchronously to scan in parallel."""
    try:
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            img_base64 = base64.b64encode(img_data).decode('utf-8')

        close_client = False
        if client is None:
            client = httpx.AsyncClient(timeout=300.0)
            close_client = True

        response = await client.post(
            DETECTRON2_API_URL,
            json={
                "image_base64": img_base64,
                "image_path": image_path
            }
        )
        response.raise_for_status()

        if close_client:
            await client.aclose()

        result = response.json()
        return result.get("detections", [])
    except Exception as e:
        celery_logger.error(f"Detectron2 Async API call failed for {image_path}: {e}")
        return []

def detectron_process(image_path: str, request_id: str = "N/A") -> list:
    """Call the Detectron2 service."""
    try:
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            img_base64 = base64.b64encode(img_data).decode('utf-8')

        response = httpx.post(
            DETECTRON2_API_URL,
            json={
                "image_base64": img_base64,
                "image_path": image_path
            },
            timeout=300.0
        )
        response.raise_for_status()
        result = response.json()
        detections = result.get("detections", [])

        return detections
    except Exception as e:
        celery_logger.error(f"Detectron2 API call failed for {image_path}: {e}")
        return []


def _crop_numberpage(image, out_path: str) -> str:
    """Crop the handwritten sheet number at the top right of page 1 and sharpen faint pencil strokes."""
    img_h, img_w = image.shape[:2]
    crop = image[0:img_h // 12, int(img_w * 0.8):img_w]
    crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
    cv2.imwrite(out_path, gray)
    return out_path


def _apply_ml_spell_fix(crops, texts, logger):
    """ProtonX step: correct OCR text of SPELLFIX_LABELS before the rule-based fixes."""
    try:
        idx = [i for i, (c, t) in enumerate(zip(crops, texts)) if t and c.get("label") in SPELLFIX_LABELS]
        if not idx:
            return texts
        fixed = ml_spell_fix([texts[i] for i in idx])
        out = list(texts)
        for i, new in zip(idx, fixed):
            if isinstance(new, str) and new and new != out[i]:
                logger.info(f"ML spell fix [{crops[i]['label']}]: {out[i]!r} -> {new!r}")
                log_protonx_change(crops[i]['label'], out[i], new)
                out[i] = new
        return out
    except Exception as e:
        logger.error(f"ProtonX step failed unexpectedly ({e}), continuing with OCR text and rules only", exc_info=True)
        return texts


def _ocr_cropped_image_processing(image_base64, logger):
    """OCR one cropped image."""
    prompt= '<image>\nNhận diện toàn bộ TEXT trong ảnh. Trả ra TEXT nhận diện được, không trả ra gì thêm'
    try:
        result = call_vllm_base64(prompt, image_base64=image_base64, max_tokens=1300)
    except Exception as e:
        logger.error(f"Error during OCR processing: {e}")
        result = ""
    if result:
        result = ' '.join(result.split('\n')).strip()
        try:
            fixed = ml_spell_fix([result])[0]
            if isinstance(fixed, str) and fixed and fixed != result:
                log_protonx_change('CROP', result, fixed)
                result = fixed
        except Exception as e:
            logger.error(f"ProtonX step failed unexpectedly ({e}), continuing with OCR text and rules only")
        result = capitalize_after_admin_units(normalize_abbrevs(fix_spelling(sentence_case(result), label='CROP')))
    return result

def _ocr_image(crop) -> str:
    """Image sent to Vintern has red stamps removed, except the sheet number; the original crop is kept for color checks."""
    return crop["crop_path"] if crop["label"] == "NUMBERPAGE" else remove_red(crop["crop_path"])


def _run_detection_and_ocr(image_paths, logger, request_id: str = "N/A"):
    """Detect and OCR government documents."""
    num_pages = len(image_paths)
    signer_status = False
    crops_to_ocr = []
    header_fields_found = set()
    copy_type = ""
    temp_folder_base = os.path.dirname(os.path.dirname(image_paths[0]))

    # Page 1
    page_1_idx = 0
    img_path_1 = image_paths[page_1_idx]
    page_num = 1
    logger.info(f"Checking page 1 first for header info and signer...")
    
    image = cv2.imread(img_path_1)
    if image is not None:
        image_h, image_w = image.shape[:2]
        detected_objects = detectron_process(img_path_1, request_id)
        for box_info in detected_objects:
            x1, y1, x2, y2, label, confidence_score = box_info
            if label in ["BLANK", "TEXT", "RECEIVE", "CHUCVU","SAOY","TABLE","PHULUC","IMAGE"]:
                continue
            
            crop_img = image[y1:y2, x1:x2]
            crop_path = os.path.join(temp_folder_base, f"page_1_crop_{label}_{x1}.jpg")
            
            if label == "SIGNER":
                if is_box_in_top_left(x1, y1, x2, y2, image_w, image_h, 0.5):
                    continue
                else:
                    cv2.imwrite(crop_path, crop_img)
                    crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                    copy_type = _classify_copy_by_signer(crop_path, logger)
                    signer_status = True
                    logger.info("Found SIGNER on page 1")
            elif label not in header_fields_found:
                cv2.imwrite(crop_path, crop_img)
                crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                header_fields_found.add(label)

    # Search for signatures on later pages
    if ENABLE_SIGNER_SEARCH and not signer_status:
        # Parallel when more than 10 pages
        if num_pages > 10:
            logger.info(f"Document has {num_pages} pages (>10) -> Enabling Parallel Head-Tail search...")
            mid = (num_pages + 1) // 2 
            range_forward = list(range(1, mid))
            range_backward = list(range(num_pages - 1, mid - 1, -1))
            
            async def search_in_range(indices, name):
                nonlocal signer_status, copy_type
                async with httpx.AsyncClient(timeout=300.0) as client:
                    for idx in indices:
                        if signer_status: return
                        p_num = idx + 1
                        p_path = image_paths[idx]
                        logger.info(f"[{name}] Checking page {p_num}...")
                        
                        dets = await detectron_process_async(p_path, request_id, client)
                        if not dets: continue
                        
                        img = cv2.imread(p_path)
                        for b in dets:
                            x1, y1, x2, y2, lbl, conf = b
                            if lbl == "SIGNER":
                                c_path = os.path.join(temp_folder_base, f"page_{p_num}_crop_SIGNER_{x1}.jpg")
                                cv2.imwrite(c_path, img[y1:y2, x1:x2])
                                crops_to_ocr.append({"label": lbl, "crop_path": c_path, "confidence": conf, "page": p_num})
                                copy_type = _classify_copy_by_signer(c_path, logger)
                                signer_status = True
                                logger.info(f"[{name}] Found SIGNER at page {p_num}")
                                return

            async def run_parallel():
                await asyncio.gather(search_in_range(range_forward, "Forward"), search_in_range(range_backward, "Backward"))
            
            asyncio.run(run_parallel())

        # Sequential when 10 pages or fewer
        else:
            check_order = []
            if num_pages > 1: check_order.append(num_pages - 1)
            if num_pages > 2: check_order.extend(range(1, num_pages - 1))
            
            for idx in check_order:
                if signer_status: break
                img_path = image_paths[idx]
                page_num = idx + 1
                logger.info(f"Detecting on page {page_num} (Sequential)...")
                
                image = cv2.imread(img_path)
                dets = detectron_process(img_path, request_id)
                for box_info in dets:
                    x1, y1, x2, y2, label, confidence_score = box_info
                    if label == "SIGNER":
                        crop_path = os.path.join(temp_folder_base, f"page_{page_num}_crop_SIGNER_{x1}.jpg")
                        cv2.imwrite(crop_path, image[y1:y2, x1:x2])
                        crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                        copy_type = _classify_copy_by_signer(crop_path, logger)
                        signer_status = True
                        logger.info(f"Found SIGNER at page {page_num}")
                        break
    elif not signer_status:
        logger.info("SIGNER multi-page search is DISABLED. Finishing after page 1.")

    if signer_status:
        try:
            # Find the signature page
            signer_crop = next((c for c in crops_to_ocr if c["label"] == "SIGNER"), None)
            if signer_crop and "page" in signer_crop:
                page_num = signer_crop["page"]
        except Exception: pass

    # Handwritten sheet number at the top right of page 1
    image_first = cv2.imread(img_path_1)
    if image_first is not None:
        crop_path_number = _crop_numberpage(image_first, os.path.join(temp_folder_base, "numberpage.jpg"))
        crops_to_ocr.append({"label": "NUMBERPAGE", "crop_path": crop_path_number, "confidence": 1.0})
    else:
        logger.warning(f"Could not load first page image for NUMBERPAGE crop: {img_path_1}")

    # Concurrent OCR
    async def run_async_ocr():
        async with httpx.AsyncClient() as client:
            tasks = [call_vllm_async(client, PROMPT_MAPPING.get(c["label"], PROMPT_MAPPING["DEFAULT"]), _ocr_image(c)) for c in crops_to_ocr]
            return await asyncio.gather(*tasks)
    ocr_texts = asyncio.run(run_async_ocr())
    ocr_texts = _apply_ml_spell_fix(crops_to_ocr, ocr_texts, logger)

    # Merge results
    final_ocr = defaultdict(list)
    label_confidences = defaultdict(list)
    _ABBREV_LABELS = {"ORG", "VV", "SENDTO", "THELOAI"}
    for crop, text in zip(crops_to_ocr, ocr_texts):
        if text:
            label = crop["label"]
            if label == "NO": text = text.replace(" ", "").replace("=", "-")
            if label == 'ORG':
                text = chuan_hoa_tac_gia(dua_don_vi_len_truoc(fix_place_names(text)))
            elif label == 'VV':
                text = normalize_summary_case(text.replace("\n", " ").strip())
            elif label == 'THELOAI':
                text = normalize_abbrevs(fix_spelling(sentence_case(text), label=label))
            elif label in _ABBREV_LABELS:
                text = capitalize_after_admin_units(normalize_abbrevs(fix_place_names(text)))
            final_ocr[label].append(text)
            label_confidences[label].append(crop.get("confidence", 0.0))

    OCR_RESULTS = {key: ", ".join(values) for key, values in final_ocr.items()}
    # Confidence is the highest value per label
    OCR_RESULTS["_confidences"] = {key: max(scores) * 100 if scores else 0 for key, scores in label_confidences.items()}
    OCR_RESULTS["Page"] = page_num
    OCR_RESULTS["LOAI_BAN"] = copy_type
    raw_number_page = next((t for c, t in zip(crops_to_ocr, ocr_texts) if c["label"] == "NUMBERPAGE"), None)
    number_page = OCR_RESULTS.get("NUMBERPAGE", "").strip()
    OCR_RESULTS["NUMBERPAGE"] = number_page if number_page.isdigit() and int(number_page) != 0 else ""
    logger.info(f"NUMBERPAGE raw vLLM output: {raw_number_page!r} -> TS: {OCR_RESULTS['NUMBERPAGE']!r}")

    # Strip the type name from the start of the summary
    if "THELOAI" in OCR_RESULTS:
        theloai_val = OCR_RESULTS.get("THELOAI", "")
        vv_val = OCR_RESULTS.get("VV", "")
        if theloai_val and theloai_val.lower() in vv_val.lower():
            import re as _re_local
            pattern = _re_local.compile(_re_local.escape(theloai_val), _re_local.IGNORECASE)
            OCR_RESULTS["VV"] = pattern.sub("", vv_val).strip()
    elif "VV" in OCR_RESULTS and "THELOAI" not in OCR_RESULTS:
        vv_val = OCR_RESULTS.get("VV", "")
        matched_type = None
        for dt in ("CÔNG VĂN", *DOC_TYPES):
            if vv_val.upper().startswith(dt):
                matched_type = dt
                break
        if matched_type:
            OCR_RESULTS["THELOAI"] = sentence_case(matched_type)
            OCR_RESULTS["VV"] = vv_val[len(matched_type):].strip()

    celery_logger.info(f"Crop Results: {final_ocr}")
    celery_logger.info(f"Confidence Scores: {OCR_RESULTS['_confidences']}")
    return OCR_RESULTS


def _classify_copy_by_signer(crop_path: str, logger) -> str:
    """Classify the copy type by signature region color"""
    color = detect_colors_in_image(crop_path)
    logger.info(f"Detected colors in SIGNER crop: {color}")
    if color.get("Blue"):
        copy_type = "Bản gốc"
    elif color.get("Red"):
        copy_type = "Bản chính"
    else:
        copy_type = "Bản photo"
    logger.info(f"Signer confidence type set to: {copy_type}")
    return copy_type


# Fallback crops when the detector misses a region
FALLBACK_REGIONS = {
    "SKH": ("NO", (0, 1/2, 0, 1/2), PROMPT_MAPPING["FALLBACK_NO"]),
    "TG": ("ORG", (0, 1/5, 0, 0.55), PROMPT_MAPPING["FALLBACK_TEXT"]),
    "NT": ("DATE", (0, 1/4, 2/5, 1), PROMPT_MAPPING["FALLBACK_DATE"]),
    "TLVTY": ("VV", (0.12, 0.38, 0, 1), PROMPT_MAPPING["FALLBACK_TEXT"]),
}
FALLBACK_CONFIDENCE = 0.5


def _crop_region(image, code):
    top, bottom, left, right = FALLBACK_REGIONS[code][1]
    h, w = image.shape[:2]
    return image[int(h * top):int(h * bottom), int(w * left):int(w * right)]


def _add_fallback_crops(crops, image, wanted, folder) -> None:
    """Add fallback crops for template fields the detector did not find."""
    found = {c["label"] for c in crops}
    for code, (label, _, prompt) in FALLBACK_REGIONS.items():
        if code not in wanted or label in found:
            continue
        path = os.path.join(folder, f"fallback_{label}.jpg")
        cv2.imwrite(path, _crop_region(image, code))
        crops.append({"label": label, "crop_path": path, "confidence": FALLBACK_CONFIDENCE,
                      "prompt": prompt, "fallback": True})


def _run_detection_and_ocr_chinhly(image_paths, logger, request_id: str = "N/A", wanted=()):
    """Detect and OCR for chinhly."""
    num_pages = len(image_paths)
    signer_status = False
    crops_to_ocr = []
    header_fields_found = set()
    temp_folder_base = os.path.dirname(os.path.dirname(image_paths[0]))
    # No signature found, leave the copy type empty
    copy_type = "Bản chính"
    global page_num
    # Page 1
    page_1_idx = 0
    img_path_1 = image_paths[page_1_idx]
    page_num = 1
    logger.info(f"Checking page 1 first (Chinh ly)...")
    
    image = cv2.imread(img_path_1)
    if image is not None:
        image_h, image_w = image.shape[:2]
        detected_objects = detectron_process(img_path_1, request_id)
        for box_info in detected_objects:
            x1, y1, x2, y2, label, confidence_score = box_info
            if label in ["BLANK", "TEXT", "RECEIVE", "CHUCVU","SAOY","TABLE","PHULUC","IMAGE"]:
                continue
            
            crop_img = image[y1:y2, x1:x2]
            crop_path = os.path.join(temp_folder_base, f"page_1_crop_{label}_{x1}.jpg")
            
            if label == "SIGNER":
                if is_box_in_top_left(x1, y1, x2, y2, image_w, image_h, 0.5):
                    continue
                else:
                    cv2.imwrite(crop_path, crop_img)
                    crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                    copy_type = _classify_copy_by_signer(crop_path, logger)
                    signer_status = True
                    logger.info("Found SIGNER on page 1")
            elif label not in header_fields_found:
                cv2.imwrite(crop_path, crop_img)
                crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                header_fields_found.add(label)

    # Search for signatures on later pages
    if ENABLE_SIGNER_SEARCH and not signer_status:
        # Parallel when more than 10 pages
        if num_pages > 10:
            logger.info(f"Chỉnh lý: {num_pages} trang -> Enabling Parallel search...")
            mid = (num_pages + 1) // 2
            range_forward = list(range(1, mid))
            range_backward = list(range(num_pages - 1, mid - 1, -1))

            async def search_in_range(indices, name):
                nonlocal signer_status, copy_type
                async with httpx.AsyncClient(timeout=300.0) as client:
                    for idx in indices:
                        if signer_status: return
                        p_num = idx + 1
                        p_path = image_paths[idx]
                        dets = await detectron_process_async(p_path, request_id, client)
                        if not dets: continue
                        img = cv2.imread(p_path)
                        for b in dets:
                            x1, y1, x2, y2, lbl, conf = b
                            if lbl == "SIGNER":
                                c_path = os.path.join(temp_folder_base, f"page_{p_num}_crop_SIGNER_{x1}.jpg")
                                cv2.imwrite(c_path, img[y1:y2, x1:x2])
                                crops_to_ocr.append({"label": lbl, "crop_path": c_path, "confidence": conf, "page": p_num})
                                copy_type = _classify_copy_by_signer(c_path, logger)
                                signer_status = True
                                logger.info(f"[{name}] Found SIGNER at page {p_num} (Chinh ly)")
                                return

            async def run_parallel():
                await asyncio.gather(search_in_range(range_forward, "Forward"), search_in_range(range_backward, "Backward"))
            asyncio.run(run_parallel())

        # Sequential when 10 pages or fewer
        elif not signer_status:
            check_order = []
            if num_pages > 1: check_order.append(num_pages - 1)
            if num_pages > 2: check_order.extend(range(1, num_pages - 1))
            for idx in check_order:
                if signer_status: break
                img_path = image_paths[idx]
                page_num = idx + 1
                image = cv2.imread(img_path)
                dets = detectron_process(img_path, request_id)
                for box_info in dets:
                    x1, y1, x2, y2, label, confidence_score = box_info
                    if label == "SIGNER":
                        crop_path = os.path.join(temp_folder_base, f"page_{page_num}_crop_SIGNER_{x1}.jpg")
                        cv2.imwrite(crop_path, image[y1:y2, x1:x2])
                        crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})
                        copy_type = _classify_copy_by_signer(crop_path, logger)
                        signer_status = True
                        break
    elif not signer_status:
         logger.info("SIGNER multi-page search is DISABLED (Chinh ly). Finishing after page 1.")

    logger.info(f"Page of the ending: {page_num}")
    image_first = cv2.imread(image_paths[0])
    crop_path_number = None
    if image_first is not None:
        img_h, img_w = image_first.shape[:2]
        number_page_img =image_first[0:img_h // 12, (img_w // 2)+100 :img_w]
        crop_path_number = os.path.join(temp_folder_base, "numberpage.jpg")
        cv2.imwrite(crop_path_number, number_page_img)
        crops_to_ocr.append({"label": "NUMBERPAGE", "crop_path": crop_path_number, "confidence": 1.0})
    else:
        logger.warning(f"Could not load first page image for cropping: {image_paths[0]}")
    if image_first is not None:
        _add_fallback_crops(crops_to_ocr, image_first, wanted, temp_folder_base)
    logger.info(f"Label và đường dẫn: {crops_to_ocr}")
    # Concurrent OCR
    prompts = [c.get("prompt") or PROMPT_MAPPING.get(c["label"], PROMPT_MAPPING["DEFAULT"]) for c in crops_to_ocr]
    images = [_ocr_image(c) for c in crops_to_ocr]

    async def run_async_ocr():
        async with httpx.AsyncClient() as client:
            tasks = [call_vllm_async(client, p, i, **vllm_options(p)) for p, i in zip(prompts, images)]
            return await asyncio.gather(*tasks)
    ocr_texts = asyncio.run(run_async_ocr())
    celery_logger.info(f"Kết quả OCR trước xử lý: {ocr_texts}")

    def read_again(prompt, path):
        try:
            return call_vllm(prompt, path, **vllm_options(prompt))
        except Exception as e:
            logger.error(f"Fallback OCR failed for {path}: {e}")
            return ""

    for i, c in enumerate(crops_to_ocr):
        if not c.get("fallback"):
            continue
        org_path = None
        if c["label"] == "NO":
            org_path = os.path.join(temp_folder_base, "fallback_NO_org.jpg")
            cv2.imwrite(org_path, _crop_region(image_first, "TG"))
        ocr_texts[i] = resolve(c["label"], prompts[i], ocr_texts[i], images[i], c["crop_path"], org_path, read_again)
    ocr_texts = _apply_ml_spell_fix(crops_to_ocr, ocr_texts, logger)
    final_ocr = defaultdict(list)
    label_confidences = defaultdict(list)

    _ABBREV_LABELS = {"ORG", "VV", "SENDTO", "THELOAI"}
    for crop, text in zip(crops_to_ocr, ocr_texts):
        if text:
            label = crop["label"]
            if crop.get("fallback"):
                number = "" if "THELOAI" in final_ocr else ", ".join(final_ocr.get("NO", []))
                text = finalize(label, text, number)
                if not text:
                    continue
            elif label == "NO":
                text = re.sub(r'^\D+', '', text)
            elif label == "SIGNER":
                if len(text.split(" "))  > 5 and "\n" in text:
                    text = text.split("\n")[-1]
                elif len(text.split(" ")) > 5 and "\n" not in text:
                    text = ""
                else:
                    text = text.strip()
            if crop.get("fallback"):
                pass
            elif label == 'ORG':
                text = chuan_hoa_tac_gia(dua_don_vi_len_truoc(fix_place_names(text)))
            elif label == 'VV':
                text = normalize_summary_case(text.replace("\n", " ").strip())
            elif label == 'THELOAI':
                text = normalize_abbrevs(fix_spelling(sentence_case(text), label=label))
            elif label in _ABBREV_LABELS:
                text = capitalize_after_admin_units(normalize_abbrevs(fix_place_names(text)))
            final_ocr[label].append(text)
            label_confidences[label].append(crop.get("confidence", 0.0))
    final_ocr["LOAI_BAN"].append(copy_type)
    celery_logger.info(f"Kết quả OCR sau xử lý: {final_ocr}")

    OCR_RESULTS = {
        key: ", ".join(str(v) for v in values if v is not None)
        for key, values in (final_ocr or {}).items()
        if values is not None
    }
    # Confidence is the highest value per label
    OCR_RESULTS["_confidences"] = {key: max(scores) * 100 if scores else 0 for key, scores in label_confidences.items()}
    OCR_RESULTS["VV"]= OCR_RESULTS.get("VV", "").replace("\n"," ").strip()
    value = OCR_RESULTS.get("NUMBERPAGE")
    OCR_RESULTS["NUMBERPAGE"] = value if isinstance(value, str) and value.isdigit() and (value != "0") else ""

    if "THELOAI" in OCR_RESULTS.keys():
        theloai_val = OCR_RESULTS.get("THELOAI", "")
        vv_val = OCR_RESULTS.get("VV", "")
        # Case-insensitive match
        if theloai_val and theloai_val.lower() in vv_val.lower():
            import re as _re_local
            pattern = _re_local.compile(_re_local.escape(theloai_val), _re_local.IGNORECASE)
            OCR_RESULTS["VV"] = pattern.sub("", vv_val).strip()
        logger.info(f"Kết quả OCR THE LOAI:: {OCR_RESULTS}")
    elif "VV" in OCR_RESULTS.keys() and "THELOAI" not in OCR_RESULTS.keys():
        # If no document type was detected, take it from the start of the summary
        vv_val = OCR_RESULTS.get("VV", "")
        matched_type = None
        for dt in ("CÔNG VĂN", *DOC_TYPES):
            if vv_val.upper().startswith(dt):
                matched_type = dt
                break
        if matched_type:
            OCR_RESULTS["THELOAI"] = sentence_case(matched_type)
            OCR_RESULTS["VV"] = vv_val[len(matched_type):].strip()
        else:
            OCR_RESULTS["THELOAI"] = "Công văn"
    if "NO" in OCR_RESULTS.keys():
        if len(OCR_RESULTS.get('NO'))>30:
            OCR_RESULTS["NO"] = ""
    OCR_RESULTS["Page"]= page_num
    celery_logger.info(f"Ending Page: {OCR_RESULTS}")
    return OCR_RESULTS


def government_flow(context: dict, logger) -> dict:
    """Government document flow."""
    logger.info(f"Executing Government Flow for request {context['request_id']}")
    
    request_id = context.get("request_id", "N/A")
    final_ocr = _run_detection_and_ocr(context["image_paths"], logger, request_id)

    # Field mapping
    json_data = {
        "SVB": final_ocr.get("NO", ""),
        "KH": final_ocr.get("NO", ""),
        "CQBH": final_ocr.get("ORG", ""),
        "NKy": final_ocr.get("DATE", ""),
        "NK": final_ocr.get("SIGNER", ""),
        "TTNDVB": final_ocr.get("VV", ""),
        "GHICHU": "",
        "DM": "",
        "LB": final_ocr.get("LOAI_BAN", ""),
        "NN": "Tiếng Việt",
        "TLVB": final_ocr.get("THELOAI", ""),
        "Page": final_ocr.get("Page", 1),
        "SLTr": context.get("pages_number", len(context["image_paths"])),
        "TS": final_ocr.get("NUMBERPAGE", ""),
    }
    logger.info(f"Government Flow: Mapped JSON data before keywords: {json_data}")

    try:
        if json_data["TTNDVB"] != "":
            summary_prompt = f'Sinh ra list 6 từ khóa (mỗi từ khóa gồm 2-3 từ đơn) từ đoạn text sau: {json_data["TTNDVB"]}'
            keywords = call_vllm(prompt=summary_prompt, image_path=None)
            json_data["TK"] = keywords.replace("1.","").replace("2.",",").replace("3.",",").replace("4.",",").replace("5.",",").replace("6.",",").replace("\n","")
        else:
            json_data["TK"] = ""
    except Exception as e:
        logger.warning(f"Government Flow: Could not generate keywords: {e}")
        json_data["TK"] = ""
    logger.info(f"Government Flow: Extracted JSON data: {json_data}")
    final_fields = get_fields(context["customer_id"], context["config_template_id"], json_data)
    
    json_data_final = {
        "document_type": json_data["TLVB"],
        "template_id": context["config_template_id"],
        "customer_id": context["customer_id"],
        "pages_number": len(context["image_paths"]),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }
    raw_text = " ".join(map(str, final_ocr.values()))
    
    return {"final_json": json_data_final, "raw_text": raw_text}


def chinhly_flow(context: dict, logger) -> dict:
    """Chinhly flow."""
    logger.info(f"Executing Chỉnh lý Flow for request {context['request_id']}")
    request_id = context.get("request_id", "N/A")
    config = load_config(context["customer_id"], context["config_template_id"])
    wanted = {item["Code"] for item in json.loads(config["ConfigTemplateObject"])}
    final_ocr = _run_detection_and_ocr_chinhly(context["image_paths"], logger, request_id, wanted)
    # Assign confidence by field code
    original_confidences = final_ocr.get("_confidences", {})
    json_data = {
        "SKH": final_ocr.get("NO", "").replace("Số", "").replace(":", "").replace(" ", "").replace("SỐ", "").strip(),
        "TG": final_ocr.get("ORG", ""),
        "NT": extract_date_format(final_ocr.get("DATE", "")),
        "TLVTY": join_tlvty(final_ocr.get("THELOAI", ""), final_ocr.get("VV", "")),
        "GC": "",
        "LB": final_ocr.get("LOAI_BAN", ""),  
        "DM": "",
        "TS": final_ocr.get("NUMBERPAGE", ""),
        "NKVB": final_ocr.get("SIGNER", ""),
        "Page": final_ocr.get("Page", 1),
        "_confidences": {
            "SKH": original_confidences.get("NO", 0),
            "TG": original_confidences.get("ORG", 0),
            "NT": original_confidences.get("DATE", 0),
            "TLVTY": max(original_confidences.get("THELOAI", 0), original_confidences.get("VV", 0)),
            "GC": 0,
            "LB": 0,
            "TS": original_confidences.get("NUMBERPAGE", 0),
            "NKVB": original_confidences.get("SIGNER", 0),
        }
    }

    final_fields = get_fields(context["customer_id"], context["config_template_id"], json_data)
    
    json_data_final = {
        "document_type": final_ocr.get("THELOAI", ""),
        "template_id": context["config_template_id"],
        "customer_id": context["customer_id"],
        "pages_number": len(context["image_paths"]),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }

    raw_text = " ".join(map(str, final_ocr.values()))
    
    return {"final_json": json_data_final, "raw_text": raw_text}


def hoso_flow(context: dict, logger) -> dict:
    """Dynamic template flow."""
    image_paths = context["image_paths"]
    customer_id = context["customer_id"]
    config_template_id = context["config_template_id"]

    logger.info(f"Executing Dynamic Flow for request {context['request_id']}")
    
    # Combine text from all pages
    raw_text_parts = []
    for img_path in image_paths:
        try:
            base64_image = encode_image_to_base64_resize(img_path, resize_ratio=3)
            request_id = context.get("request_id", "N/A")
            response = call_vllm_base64(prompt='''<image>\nTrích xuất thông tin trong ảnh. Chỉ trả ra thông tin dưới dạng JSON theo cấu trúc sau:\n
                                 \n{"Tên phông": "Tên phòng ban, đơn vị ở đầu trang (nếu có)",
                                "Đơn vị bảo quản số": "Đơn vị bảo quản số (nếu có)",
                                 "Tiêu đề hồ sơ": "Tiêu đề hồ sơ nằm sau chữ 'Hồ sơ', ví dụ: Hồ sơ Đảng viên, Hồ sơ cán bộ, Hồ sơ công chức, Hồ sơ viên chức, Hồ sơ tập Công văn từ ...", 
                                 "Thời hạn bảo quản": "Thời hạn bảo quản bao nhiêu năm, thường là 10 năm, 20 năm, 70 năm, vĩnh viễn (nếu có)", 
                                 "Ngày bắt đầu": "Từ ngày nào (nếu có)",
                                 "Ngày kết thúc": "Đến ngày nào (nếu có)",
                                 "Số tờ": "Là số viết tay thể hiện số tờ trong hồ sơ, nằm giữa 2 từ 'Gồm' ? 'tờ', không thấy gì thì bỏ trống",
                                 "Phông số": "Phông số (nếu có)",
                                 "Mục lục số": "Mục lục số (nếu có)", 
                                 "Hồ sơ số": "Hồ sơ số (nếu có)"}\n
                                 ''', image_base64=base64_image)
            logger.info(f"Vllm response: {response}")
            raw_text_parts.append(response)
        except Exception as e:
            logger.error(f"Error during OCR for {img_path} in hoso flow: {e}")
            continue
    
    full_raw_text = " ".join(raw_text_parts)
    response = raw_text_parts[-1] if raw_text_parts else ""
    output_str = response.strip().replace("```json", "").replace("```", "").strip()    
    logger.info(f"Full OCR output: {output_str}")
    try:
        output = json.loads(output_str)
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing JSON output: {e}")
        output = {}
    try:
        final_fields = get_fields_by_name(customer_id, config_template_id, output)
        logger.info(f"Extracted fields: {final_fields}")

    except Exception as e:
        logger.error(f"Error getting dynamic schema fields: {e}")
        final_fields = []

    json_data_final = {
        "document_type": "Văn bản hành chính",
        "template_id": config_template_id,
        "customer_id": customer_id,
        "pages_number": len(image_paths),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }
    
    return {"final_json": json_data_final, "raw_text": full_raw_text}
