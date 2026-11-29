"""Vietnamese templates for cross-lingual event detection experiments."""

# ── Verbalizer: relation templates ──────────────────────────────────
TEMPLATES_VI = {
    "BEFORE":   "{head} thường xảy ra trước {tail}.",
    "AFTER":    "{head} thường xảy ra sau {tail}.",
    "EQUAL":    "{head} và {tail} thường xảy ra đồng thời.",
    "CAUSE":    "{head} có thể gây ra hoặc dẫn đến {tail}.",
    "CAUSEDBY": "{head} thường được gây ra bởi {tail}.",
    "SUBSUPER": "{head} là một loại cụ thể của sự kiện {tail}.",
    "SUPERSUB": "{head} là phạm trù rộng bao gồm {tail}.",
    "COSUPER":  "{head} và {tail} là các loại sự kiện tương tự nhau.",
}

# ── Verbalizer: relation meanings (for LLM verbalization) ──────────
RELATION_MEANINGS_VI = {
    "BEFORE":   "thời gian — sự kiện đầu xảy ra trước sự kiện sau",
    "AFTER":    "thời gian — sự kiện đầu xảy ra sau sự kiện sau",
    "EQUAL":    "thời gian — cả hai sự kiện xảy ra đồng thời",
    "CAUSE":    "nhân quả — sự kiện đầu gây ra sự kiện sau",
    "CAUSEDBY": "nhân quả — sự kiện đầu được gây ra bởi sự kiện sau",
    "SUBSUPER": "phân cấp — sự kiện đầu là loại con của sự kiện sau",
    "SUPERSUB": "phân cấp — sự kiện đầu là loại cha của sự kiện sau",
    "COSUPER":  "phân cấp — cả hai cùng thuộc một loại cha",
}

# ── Verbalizer: LLM verbalization prompt ────────────────────────────
VERBALIZER_PROMPT_VI = (
    'Câu văn: "{sentence}"\n\n'
    "Bộ ba tri thức: ({head}, {relation}, {tail})\n"
    "Ý nghĩa: {meaning}\n\n"
    "Viết MỘT câu tiếng Việt tự nhiên (15-25 từ) giải thích "
    "mối quan hệ {relation} giữa {head} và {tail}, "
    "phù hợp với câu văn đã cho.\n"
    "Chỉ trả lời câu đó, không thêm gì khác."
)

# ── Prompt Builder: scoring prompt ──────────────────────────────────
PROMPT_BUILDER_TEMPLATE_VI = (
    'Câu văn: "{sentence}"\n'
    'Từ kích hoạt: "{trigger}"\n'
    "Loại sự kiện: {event_type} — {definition}\n"
    "Tri thức liên quan:\n{knowledge}\n\n"
    'Từ "{trigger}" có kích hoạt sự kiện {event_type} không? '
    "Chỉ trả lời một điểm số từ 0.0 đến 1.0."
)

# ── Scorer: contrastive prompt (chain-of-thought) ──────────────────
PROMPT_CONTRASTIVE_VI = (
    'Câu văn: "{sentence}"\n'
    'Từ kích hoạt (trigger): "{trigger}"\n\n'
    "Cả hai ứng viên đều thuộc họ sự kiện {parent}. "
    "Hãy xác định loại sự kiện phụ nào mô tả chính xác hơn từ kích hoạt:\n\n"
    "LỰA CHỌN A — {type_a}\n"
    "  Định nghĩa: {def_a}\n"
    "  Ngữ cảnh ontology: {know_a}\n\n"
    "LỰA CHỌN B — {type_b}\n"
    "  Định nghĩa: {def_b}\n"
    "  Ngữ cảnh ontology: {know_b}\n\n"
    'Tập trung vào từ kích hoạt "{trigger}" trong câu văn trên.\n'
    'Bước 1 — Từ kích hoạt "{trigger}" thể hiện hành động cụ thể gì?\n'
    "Bước 2 — Định nghĩa nào (A hay B) mô tả chính xác hành động đó hơn?\n"
    'Chỉ trả lời TÊN LOẠI SỰ KIỆN chính xác (hoặc "{type_a}" hoặc "{type_b}"), '
    "không thêm gì khác."
)

# ── Scorer: standard ranking prompt ────────────────────────────────
PROMPT_STANDARD_VI = (
    'Câu văn: "{sentence}"\n'
    'Từ kích hoạt: "{trigger}"\n\n'
    "Các loại sự kiện ứng viên:\n{candidates_block}\n\n"
    'Bước 1 — Từ "{trigger}" có nghĩa cụ thể gì trong câu này?\n'
    "Bước 2 — Loại sự kiện nào phù hợp nhất?\n"
    "Chỉ trả lời TÊN LOẠI SỰ KIỆN chính xác từ danh sách trên, không thêm gì khác."
)
