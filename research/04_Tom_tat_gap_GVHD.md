# Tóm tắt trình Giảng viên hướng dẫn

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006 — Hệ thống Thông tin
**GVHD:** PGS.TS. Trần Trọng Hiếu
**Ngày:** 22/09/2026
**Nội dung:** Báo cáo kết quả phân tích bài báo nền, đề xuất **3 điều chỉnh** so với đề cương đã duyệt

---

## 1. Tóm tắt một trang

Sau khi phân tích kỹ bài báo nền **OntoED** (Deng et al., ACL 2021) và **đo lại trực tiếp cấu trúc ontology** mà bài báo công bố, em xin báo cáo ba phát hiện và đề xuất ba điều chỉnh tương ứng.

Ba điều chỉnh này **không thay đổi mục tiêu** của đề tài (sinh prompt tự động từ ontology sự kiện cho phát hiện sự kiện ít tài nguyên), mà làm **rõ và sắc hơn phần đóng góp khoa học**, đồng thời **giảm rủi ro** thất bại thực nghiệm.

---

## 2. Ba phát hiện từ phân tích

### Phát hiện 1 — Ontology của OntoEvent gần như không mang thông tin phân biệt

Em đã dựng lại toàn bộ đồ thị ontology từ phụ lục bài báo (Bảng 7, 8, 9) và đo:

| Chỉ số | Kết quả |
|---|---|
| Tổng cạnh mức loại (có hướng) | 1.191 |
| Trong đó cạnh **thời gian + nhân quả** | **57** |
| **Tỉ lệ cạnh mang thông tin** | **4,8%** |
| Loại sự kiện **không có cạnh thời gian/nhân quả nào** | **23 / 100** |
| Bậc đỉnh trung bình | 1,14 |

Phần còn lại (95,2%) là quan hệ phân cấp và quan hệ anh-em — vốn **giống nhau giữa các loại cùng một nhóm cha**, nên không phân biệt được gì.

**Đo trực tiếp trên các cặp dễ nhầm** (467 cặp cùng nhóm cha):

| Kích thước khác biệt | Tỉ lệ cặp |
|---|---|
| = 0 (không khác gì) | 10,9% |
| **≤ 2 cạnh** | **63,8%** |

Ví dụ điển hình — đúng cặp mà bài báo tự nêu là lỗi:

```
Robbery     : {bị gây ra bởi → Arrest}
Kidnapping  : {bị gây ra bởi → Arrest}
Theft       : {bị gây ra bởi → Arrest}
```

Ba loại có vùng láng giềng **trùng khít hoàn toàn**.

### Phát hiện 2 — Tiên đề của bài báo có chỗ không nhất quán

Bài báo khai báo `transitiveOP(EQUAL)` (quan hệ "xảy ra đồng thời" có tính bắc cầu). Khi áp dụng bao đóng bắc cầu lên chính dữ liệu của họ, **9 loại sự kiện bị gộp thành một lớp tương đương**:

```
Attack, Besieging, Conquering, Defending, Killing,
Protest, Quarreling, Use-Firearm, Violence
```

Tức hệ thống coi `Killing` và `Quarreling` là "xảy ra đồng thời". Bài báo **không chạy bộ suy diễn nào** nên lỗi này không bao giờ lộ ra — nó chỉ âm thầm làm nhiễu biểu diễn.

### Phát hiện 3 — Khoảng cách giữa "khác OntoED" và "đóng góp khoa học"

Nếu chỉ thay biểu diễn tri thức từ **vector** sang **văn bản**, thì mô tả sinh ra cho `Robbery` và `Kidnapping` sẽ **giống hệt nhau** (do Phát hiện 1). Nghĩa là ta lặp lại đúng hạn chế của OntoED, chỉ ở một hình thức khác.

Điểm khác biệt **bản chất** nằm ở chỗ: văn bản có thể **phát biểu sự khác biệt giữa hai loại**, còn phép trung bình vector thì về mặt toán học không thể. Nhưng muốn khai thác được điều đó thì phải chọn tri thức **theo tập loại ứng viên và theo câu đầu vào**, chứ không phải mô tả từng loại một cách độc lập.

---

## 3. Ba đề xuất điều chỉnh

### 📌 Điều chỉnh 1 — Làm rõ trọng tâm đóng góp

| | |
|---|---|
| **Đề cương hiện tại** | Trọng tâm là *"cỗ máy tự động sinh prompt"* với bước *"tự nhiên hóa"* tri thức (mục 2.1) |
| **Đề xuất** | Trọng tâm chuyển sang **chọn lọc tri thức có tính phân biệt, điều kiện theo ngữ cảnh**; bước tự nhiên hóa giữ nguyên nhưng **không tính là đóng góp chính** |
| **Lý do** | Kỹ thuật tự nhiên hóa tri thức (KG-to-text) đã có nhiều công trình; với LLM hiện đại, đưa bộ ba thô vào prompt cũng cho kết quả gần tương đương. Ngược lại, bài toán **chọn tri thức nào để đưa vào** dưới ràng buộc độ dài, sao cho phân biệt được các loại ứng viên, thì chưa được phát biểu trong lĩnh vực này |
| **Lợi ích** | Bài toán này **hình thức hóa được** thành tối ưu tổ hợp có ràng buộc ngân sách, hàm mục tiêu **submodular**, thuật toán tham lam có **bảo đảm xấp xỉ lý thuyết**. Đây là chỗ bám lý thuyết mà đề cương hiện chưa có |
| **Tên đề tài** | **Giữ nguyên** — chỉ làm sắc phần phát biểu đóng góp bên trong |

### 📌 Điều chỉnh 2 — Bổ sung nguồn tri thức ngoài đồ thị quan hệ

| | |
|---|---|
| **Đề cương hiện tại** | Nguồn tri thức là đồ thị quan hệ sự kiện–sự kiện (nhân quả, thời gian, phân cấp) |
| **Đề xuất** | Mở rộng thành **tri thức đa nguồn**: (a) tên loại + định nghĩa ngắn, (b) tập từ kích hoạt (trigger/lexicalization), (c) cạnh quan hệ, (d) ví dụ tương phản |
| **Lý do** | Phát hiện 1 cho thấy nguồn (c) **một mình không đủ** để phân biệt các cặp dễ nhầm. Nếu chỉ dùng (c), phần thực nghiệm gần như chắc chắn không cho kết quả |
| **Lợi ích** | (a) và (b) đều **rẻ**, và chính là thứ OntoED **bỏ phí hoàn toàn** — nên việc khai thác chúng vừa hợp lý vừa là một phát hiện có giá trị. Đồng thời (b) hỗ trợ trực tiếp cho bản địa hóa đa ngôn ngữ — đúng tinh thần mục 2.2 của đề cương |

### 📌 Điều chỉnh 3 — Giao thức tương tác với LLM

| | |
|---|---|
| **Đề cương hiện tại** | Mục 2.1: *"với mỗi loại sự kiện ứng viên và prompt tương ứng, LLM cung cấp một thước đo mức độ phù hợp"* → mỗi loại một prompt riêng |
| **Đề xuất** | Chuyển sang **một prompt chứa toàn bộ các loại ứng viên**; giữ giao thức cũ làm **đường cơ sở đối chứng** |
| **Lý do 1** | Nếu mỗi loại nằm trong một prompt riêng thì **không thể phát biểu sự khác biệt giữa chúng** — mà đó lại là điểm mạnh cốt lõi theo Phát hiện 3 |
| **Lý do 2** | Giảm chi phí tính toán khoảng **100 lần** (1 lượt gọi thay vì k lượt). Với ~6.000 câu kiểm thử và 100 loại, đây là khác biệt giữa *chạy được* và *không chạy nổi* |
| **Lý do 3** | Giải quyết luôn vấn đề mà đề cương mục 2.2 đã nêu đúng: *"chuẩn hóa điểm giữa các prompt khác độ dài, khác cấu trúc"* |
| **Chi phí phải trả** | Xuất hiện thiên lệch theo vị trí lựa chọn → khử bằng hoán vị thứ tự và lấy trung bình (kỹ thuật chuẩn) |

---

## 4. Một việc xin ý kiến thầy

### ❓ Phạm vi đa ngôn ngữ

**Tình hình:** Tên đề tài đã đăng ký là *"…Phát hiện sự kiện **Đa ngôn ngữ**…"*, và kế hoạch (mục 3, giai đoạn 01–03/2026) có bước xây dựng bộ kiểm thử tiếng Việt. Giai đoạn hiện tại em đang tập trung tiếng Anh.

**Phân tích của em:** Phần đa ngôn ngữ **không nên bỏ**, vì đó là nơi lập luận về tính mới **vững nhất**:

| Bối cảnh | Lập luận | Điểm yếu |
|---|---|---|
| Chỉ tiếng Anh | "biểu diễn văn bản tốt hơn vector" | Bị nhiễu — có thể do dùng mô hình lớn hơn, không phải do phương pháp |
| Đa ngôn ngữ | "tri thức ký hiệu **độc lập ngôn ngữ**; prototype của OntoED thì **không**" | Không bị nhiễu — OntoED **về nguyên tắc** không xây được prototype cho ngôn ngữ không có dữ liệu |

**Đề xuất:** giữ **một chương đa ngôn ngữ thu gọn** — 1 ngôn ngữ đích (tiếng Việt), tập kiểm thử dịch và thẩm định khoảng **300–500 mẫu**, thay vì một bộ dữ liệu đầy đủ.

**Kính xin ý kiến thầy** về quy mô này có phù hợp không ạ.

---

## 5. Kế hoạch tiếp theo

| GĐ | Thời lượng | Công việc | Trạng thái |
|---|---|---|---|
| 0 | 1–2 tuần | Tải OntoEvent, tái lập OntoED | ⬜ |
| 1 | 1 tuần | Đo cấu trúc ontology + độ phủ khác biệt | ✅ **xong phần cạnh quan hệ** |
| 2 | 1 tuần | Đo độ phủ trên nguồn từ kích hoạt | ⬜ chờ dataset |
| 3 | 2 tuần | Tầng thu hẹp loại ứng viên | ⬜ |
| 4 | 3–4 tuần | Hệ thống chọn lọc + sinh prompt (v1) | ⬜ |
| 5 | 2–3 tuần | Khối tương phản + giao thức một prompt | ⬜ |
| 6 | 2 tuần | Hiệu chuẩn + chạy đầy đủ các cấu hình đối chứng | ⬜ |
| 7 | 2 tuần | Kiểm định thống kê + chương đa ngôn ngữ thu gọn | ⬜ |
| 8 | — | Viết luận văn | ⬜ |

**Tổng phần thực nghiệm: ~14–17 tuần.**

⚠️ *Kế hoạch trong đề cương kết thúc 06/2026. Em xin phép báo cáo thầy về việc điều chỉnh lại mốc thời gian.*

---

## 6. Một quyết định cần thầy cho ý kiến sớm

### Đánh giá tiểu nhiệm vụ nào?

OntoED báo cáo **hai** chỉ số tách biệt: *nhận diện từ kích hoạt* (Trigger Identification) và *phân loại sự kiện* (Event Classification).

| Phương án | Nội dung | Ưu | Nhược |
|---|---|---|---|
| **(a)** | Làm đầy đủ: LLM tự tìm từ kích hoạt rồi phân loại | Tính mới cao hơn, so sánh trực tiếp được với OntoED | Kỹ thuật phức tạp hơn (trích xuất và căn chỉnh span từ đầu ra LLM) |
| **(b)** | Giới hạn: cho trước từ kích hoạt, chỉ phân loại | An toàn, tập trung vào đóng góp chính | **Bắt buộc phải chạy lại OntoED dưới cùng điều kiện**, nếu không thì so sánh không hợp lệ |

Quyết định này ảnh hưởng tới **toàn bộ chương kết quả**, nên em muốn chốt trước khi bắt đầu lập trình.

**Đề xuất của em: phương án (b)**, có kèm việc chạy lại OntoED dưới cùng điều kiện để bảo đảm công bằng.

---

## 7. Tài liệu kèm theo

| Tệp | Nội dung |
|---|---|
| `01_Phan_tich_OntoED_va_Khoang_trong_Nghien_cuu.md` | Phân tích đầy đủ bài báo + 10 hạn chế + 11 khoảng trống |
| `02_Thiet_ke_chi_tiet_G1_G2.md` | Thiết kế kỹ thuật chi tiết của phương pháp đề xuất |
| `03_Tham_dinh_huong_nghien_cuu.md` | Thẩm định hướng nghiên cứu + dự kiến câu hỏi phản biện |
| `scripts/ontology_graph_stats.py` | Mã nguồn đo cấu trúc ontology (tái lập được) |
| `scripts/out/report_graph_stats.md` | Báo cáo số liệu đầy đủ |
| `scripts/out/empty_diff_pairs.csv` | 51 cặp loại sự kiện không phân biệt được |
