"""All Vintern prompts in one table, looked up by region label."""

_EMPTY_HINT = ' Nếu không có thì trả về chuỗi rỗng "".'

PROMPT_MAPPING = {
    # Field OCR prompts
    "NO": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "DATE": '<image>\nNhận diện và trích xuất TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "ORG": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT trong ảnh, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SENDTO": '<image>\nNhận diện TEXT trong ảnh. Trả ra tên người nhận văn bản, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "VV": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SIGNER": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra họ và tên người ký văn bản, không trả ra gì thêm.NẾU KHÔNG CÓ THÔNG TIN TÊN NGƯỜI KÝ THÌ TRẢ VỀ CHUỖI RỖNG "".',
    "NUMBERPAGE": '<image>\nExtract handwriting number on image. ONLY RETURN THE NUMBER, NOTHING ELSE. If there is no handwriting number or blank, return empty string "".',
    "DEFAULT": '<image>\nTrích xuất tất cả TEXT trong ảnh, không trả ra gì thêm.',

    # Chinhly fallback when the detector misses a region
    "FALLBACK_NO": '<image>\nTrích xuất Số văn bản trong ảnh trên.' + _EMPTY_HINT,
    "FALLBACK_DATE": '<image>\nTrích xuất dòng ngày tháng năm ban hành văn bản trong ảnh.' + _EMPTY_HINT,
    # Organization and summary fallback: transcribe only, app/fallback.py extracts the fields
    "FALLBACK_TEXT": '<image>\nNhận diện TEXT trong ảnh, giữ nguyên xuống dòng.',

    # Phieutin
    "key": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "hopso": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT số nhận diện được, giữ nguyên số 0 ở đầu nếu có, không trả ra gì thêm.',
    "hososo": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT số nhận diện được, giữ nguyên số 0 ở đầu nếu có, không trả ra gì thêm.',
    "tieudehoso": '<image>\nNhận diện toàn bộ TEXT trong ảnh. Trả ra TEXT nhận diện được, giữ nguyên xuống dòng, không trả ra gì thêm.',
    "thoigiantailieu": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "soto": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra số, không trả ra gì thêm.',
    "thoigianbaoquan": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "quanlybienban": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "DEFAULT_PHIEUTIN": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
}
