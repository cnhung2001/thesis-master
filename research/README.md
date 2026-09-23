# Research Notes — Phân tích OntoED & Thiết kế hướng nghiên cứu

Tài liệu phân tích và thiết kế cho luận văn Thạc sĩ:
**"Phát triển phương pháp sinh Prompt tự động từ Ontology sự kiện cho bài toán Phát hiện sự kiện Đa ngôn ngữ trong điều kiện ít tài nguyên"**

Bài báo nền: Deng et al. (2021), *OntoED: Low-resource Event Detection with Ontology Embedding*, ACL 2021 — [arXiv:2105.10922](https://arxiv.org/abs/2105.10922)

---

## Đọc theo thứ tự

| # | Tài liệu | Nội dung |
|---|---|---|
| **01** | [Phân tích OntoED & Khoảng trống nghiên cứu](01_Phan_tich_OntoED_va_Khoang_trong_Nghien_cuu.md) | Tóm tắt bài báo · 10 hạn chế ngầm ẩn (L1–L10) · 11 khoảng trống (G1–G11) · xếp hạng |
| **02** | [Thiết kế chi tiết G1 + G2](02_Thiet_ke_chi_tiet_G1_G2.md) | Chọn lọc tri thức phân biệt + prompt tương phản · thuật toán ODPG · thực nghiệm |
| **03** | [Thẩm định hướng nghiên cứu](03_Tham_dinh_huong_nghien_cuu.md) | Khác gì OntoED · đóng góp khả thi · 10 câu phản biện dự kiến |
| **04** | [Tóm tắt trình GVHD](04_Tom_tat_gap_GVHD.md) | 3 phát hiện → 3 đề xuất điều chỉnh so với đề cương |
| **05** | [Kiến trúc hệ thống](05_Kien_truc_he_thong.md) | 8 tầng L0–L8 · sơ đồ ASCII · bản tối giản ~9 người-tuần |
| **06** | [Hình thức hóa bài toán chọn lọc](06_Hinh_thuc_hoa_bai_toan_chon_loc.md) | Chương lý thuyết: submodularity, bảo đảm xấp xỉ, chỉ số nội tại |

---

## Luận điểm trung tâm

> Đóng góp khoa học **không** phải là việc sinh prompt.
>
> Đóng góp là: **chọn các fact từ ontology sao cho tối đa hóa khả năng phân biệt giữa các loại sự kiện ứng viên, dưới ràng buộc ngân sách prompt.**

Nguyên lý cốt lõi — phản trực giác và kiểm chứng được:

> Một dữ kiện **đúng**, **liên quan**, nhưng **chung cho mọi ứng viên** thì có **giá trị bằng 0** —
> trong khi một hệ thống truy hồi theo độ liên quan sẽ chấm nó điểm **cao nhất**.

---

## Kết quả thực đo (Cổng 1 — phần A)

Chạy `scripts/ontology_graph_stats.py`. Đồ thị ontology dựng từ Bảng 7/8/9 phụ lục bài báo, **không cần dataset**.

| Chỉ số | Kết quả |
|---|---|
| Cạnh thời gian/nhân quả | **57** / tổng **1.191** cạnh mức loại |
| **Tỉ lệ cạnh mang thông tin** | **4,8%** |
| Loại **không có** cạnh T/C nào | **23 / 100** |
| Bậc T/C trung bình | 1,14 |
| Cặp cùng supertype có **diff rỗng** | 51 / 467 (**10,9%**) |
| Cặp cùng supertype có **diff ≤ 2** | 298 / 467 (**63,8%**) |

**Ví dụ điển hình** — đúng cặp mà bài báo tự nêu là lỗi (§5.2):

```
Crime.Robbery    : {(in, CAUSEDBY, Justice.Arrest)}
Crime.Kidnapping : {(in, CAUSEDBY, Justice.Arrest)}
Crime.Theft      : {(in, CAUSEDBY, Justice.Arrest)}
→ diff = 0, vùng láng giềng trùng khít hoàn toàn
```

**Phát hiện thêm — tiên đề không nhất quán:** `transitiveOP(EQUAL)` gộp 9 loại `Conflict`
(`Attack, Besieging, Conquering, Defending, Killing, Protest, Quarreling, Use-Firearm, Violence`)
thành **một lớp tương đương**. Bài báo không chạy reasoner nên lỗi này không bao giờ lộ ra.

### Kết luận Cổng 1
Đồ thị quan hệ E-E **một mình không đủ** để phân biệt các cặp dễ nhầm.
⟹ Bắt buộc dùng **tri thức đa nguồn**: tên loại + gloss, lexicalization, exemplar tương phản.

---

## Scripts

| Script | Cần dữ liệu? | Chức năng |
|---|---|---|
| [`ontology_graph_stats.py`](scripts/ontology_graph_stats.py) | ❌ Không | Thống kê đồ thị, diff coverage, kiểm tra nhất quán tiên đề, thống kê đường đi |
| [`lex_diff_coverage.py`](scripts/lex_diff_coverage.py) | ✅ OntoEvent | Diff coverage trên nguồn lexicalization |

```bash
cd research/scripts
python ontology_graph_stats.py                       # chạy được ngay
python lex_diff_coverage.py --data ../../OntoEvent --inspect   # dò schema trước
python lex_diff_coverage.py --data ../../OntoEvent
```

Kết quả ghi vào `scripts/out/`.

---

## Việc đang mở

- [ ] Chạy Cổng 1 phần B (`lex_diff_coverage.py`) — dữ liệu đã có sẵn tại `OntoEvent/`
- [ ] Viết 100 gloss cho các loại sự kiện (L0b) — không phụ thuộc gì, làm được ngay
- [ ] Chốt phạm vi đánh giá: trigger identification hay classification-given-trigger
- [ ] Trình GVHD 3 đề xuất điều chỉnh (tài liệu 04)
