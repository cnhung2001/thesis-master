# Thẩm định hướng nghiên cứu
## Đánh giá từ góc nhìn người hướng dẫn — có kèm số liệu thực đo

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006
**Tên đề tài hiện tại:** *Automatic Prompt Generation from Event Ontology for Multilingual Low-Resource Event Detection*
**Tài liệu tiền đề:** `01_Phan_tich_OntoED...`, `02_Thiet_ke_chi_tiet_G1_G2.md`
**Số liệu:** `scripts/ontology_graph_stats.py` → `scripts/out/`

---

# ⚖️ KẾT LUẬN TRƯỚC

> ## Hướng đi ĐÚNG. Nhưng pipeline đang mô tả CHƯA phải là một đóng góp — nó là một sơ đồ kiến trúc hệ thống.
>
> ## Và điểm khác biệt so với OntoED hiện đang nằm đúng vào chỗ yếu nhất của thiết kế.

Pipeline đang có:

```
Ontology Graph → Graph Retrieval → Subgraph Extraction
→ Knowledge Verbalization → Automatic Prompt Generation → LLM → Event Detection
```

Mọi khối trong sơ đồ này đều là thành phần đã biết. Nối chúng lại là **kỹ thuật**, không phải **nghiên cứu**.

**Câu hỏi kiểm tra sức khỏe của bất kỳ đề tài nào:**

> *"Khối nào trong sơ đồ này là CỦA TÔI?"*

Nếu câu trả lời là *"cả sơ đồ"* — đó là dự án tích hợp hệ thống, không phải luận văn nghiên cứu.

Phần còn lại của tài liệu này chỉ ra: khối đó là gì, đặt ở đâu, và làm sao bảo vệ được nó.

---

# CÂU 1 — Hướng này có thực sự khác OntoED không?

## 1.1. Khác — nhưng "khác" là tiêu chuẩn sai

Tất nhiên nó khác OntoED: cơ chế khác (văn bản vs vector), backbone khác (LLM vs BERT). **Tiêu chí "khác" gần như luôn được thỏa mãn, nên nó vô giá trị khi bảo vệ.**

Tiêu chí mà phản biện thực sự áp dụng:

> ### Sự khác biệt đó có tạo ra một NĂNG LỰC hoặc một HIỂU BIẾT mà OntoED không thể tạo ra không?

Nếu chỉ là thay backbone mạnh hơn, phản biện sẽ nói:

> *"+10 F1 đó là do Llama, không phải do phương pháp của em."*

Và họ **đúng**, trừ khi có đối chứng.

## 1.2. Chỗ pipeline đang lặp lại sai lầm của OntoED

Nhìn kỹ luồng: toàn bộ nó vận hành **trên từng loại sự kiện một cách độc lập**. Trích subgraph của loại `e` → diễn ngôn hóa → đưa vào prompt.

Đó **chính xác là cấu trúc của OntoED**. Khác biệt duy nhất: OntoED nén subgraph thành vector `P_k`; bạn nén nó thành đoạn văn bản.

### 📊 Bằng chứng thực đo

Tôi đã dựng lại đồ thị ontology từ phụ lục bài báo (Bảng 7, 8, 9) và chạy đo. Với bộ ba `Crime`:

```
Robbery    : {(in, CAUSEDBY, Justice.Arrest)}
Kidnapping : {(in, CAUSEDBY, Justice.Arrest)}
Theft      : {(in, CAUSEDBY, Justice.Arrest)}

⟹ diff(Robbery, Kidnapping) = 0        shared = 1
⟹ diff(Robbery, Theft)      = 0        shared = 1
⟹ diff(Kidnapping, Theft)   = 0        shared = 1
```

**Vùng láng giềng trùng khít hoàn toàn.** Sinh mô tả từ ontology cho ba loại này sẽ ra ba đoạn văn **giống hệt nhau**.

> Bạn vừa biến một prototype không phân biệt được thành một đoạn văn không phân biệt được. **Không có tiến bộ nào cả.**

## 1.3. Nguyên lý cần khắc cốt

> ### Đổi biểu diễn từ vector sang văn bản KHÔNG tự động là đóng góp khoa học.
> ### Nó chỉ là đóng góp khi việc đổi biểu diễn MUA ĐƯỢC MỘT NĂNG LỰC MỚI.

## 1.4. Năng lực mới đó là gì

Văn bản làm được một việc mà phép trung bình vector **về mặt toán học không thể làm**:

> ### Phát biểu SỰ KHÁC BIỆT giữa hai loại.

`mean(A)` và `mean(B)` không bao giờ biểu đạt được *"A khác B ở chỗ nào"*. Văn bản thì có.

⟹ **Đó mới là khác biệt bản chất so với OntoED.** Và nó buộc bạn phải chọn tri thức **theo tập ứng viên và theo câu đầu vào**, chứ không phải theo từng loại độc lập.

---

# CÂU 2 — Tính mới so với OntoED: phát biểu cho chuẩn

Ba mức phát biểu. **Bạn đang ở mức 1.**

| Mức | Phát biểu | Đánh giá |
|---|---|---|
| **1. Yếu** ❌ | *"Tôi thay ontology embedding bằng prompt sinh từ ontology"* | Đây là **thay linh kiện**. Phản biện: *"vậy đóng góp là gì ngoài việc dùng mô hình to hơn?"* |
| **2. Trung bình** ⚠️ | *"Tôi làm cho tri thức ontology trở nên tường minh và truy vết được"* | Khá hơn. Nhưng khả diễn giải là **lợi ích phụ**, khó làm trụ cột cho luận văn kỹ thuật. Và phải **đo được** mới tính |
| **3. Mạnh** ✅ | *"Tôi phát biểu lại việc dùng tri thức ontology thành bài toán **CHỌN LỌC CÓ TÍNH PHÂN BIỆT, ĐIỀU KIỆN THEO ĐẦU VÀO** — điều mà biểu diễn bằng phép trung bình vector không thể biểu đạt"* | ⭐ **Dùng phát biểu này** |

## 2.1. Vì sao mức 3 mạnh

Nó cho ra một nguyên lý phản trực giác, **kiểm chứng được bằng thực nghiệm**:

> ### Một dữ kiện ĐÚNG, LIÊN QUAN, nhưng CHUNG cho mọi ứng viên thì có giá trị bằng 0
> — trong khi RAG chuẩn sẽ chấm nó điểm CAO NHẤT.

Từ đây sinh ra:
- công thức `disc(f, C) = log(|C| / |{e ∈ C : f ∈ F(e)}|)`
- hàm mục tiêu phủ-theo-cặp submodular
- bảo đảm tham lam `½(1 − 1/e)` (KMN) + khoảng cách ILP đo được
- một thí nghiệm đối chứng sạch

**Đó là nội dung nghiên cứu, không phải kỹ thuật lắp ghép.**

## 2.2. ⚠️ Điều đang định bỏ nhưng không nên bỏ

Bạn nói *"English only, current phase"*. Cảnh báo:

### Lập luận novelty MẠNH NHẤT chỉ tồn tại trong bối cảnh đa ngôn ngữ.

| Bối cảnh | Lập luận | Độ vững |
|---|---|---|
| **Chỉ tiếng Anh** | *"văn bản tốt hơn vector"* | ⚠️ Gây tranh cãi, và **bị nhiễu bởi việc đổi backbone** |
| **Đa ngôn ngữ zero-shot** | *"tri thức ký hiệu ĐỘC LẬP NGÔN NGỮ; prototype thì KHÔNG"* | ✅ **Mang tính cấu trúc, KHÔNG bị nhiễu** |

**Lý do kỹ thuật:** prototype `P_k` của OntoED là **trung bình của các instance tiếng Anh**. Với một ngôn ngữ không có instance, OntoED **không thể xây prototype** — không phải vì thiếu dữ liệu, mà **vì định nghĩa**. Còn `(Arrest, BEFORE, Trial)` đúng ở mọi ngôn ngữ; chỉ cần đổi mẫu câu diễn ngôn hóa.

> ### 💡 Khuyến nghị
> Giữ **một chương đa ngôn ngữ thu gọn**: 1 ngôn ngữ đích, tập test dịch + thẩm định ~300–500 instance.
>
> Vừa giữ được lập luận mạnh nhất, vừa giữ đúng tên đề tài đã đăng ký. **Hai trong một.**

---

# CÂU 3 — Các đóng góp khả thi

Xếp theo **độ vững khi bị chất vấn**, không theo độ hào nhoáng.

| | Đóng góp | Tính mới | Rủi ro | Đánh giá |
|---|---|---|---|---|
| **C1** | **Phát biểu bài toán**: chọn lọc tri thức có tính phân biệt, có ngân sách, điều kiện theo đầu vào + hàm mục tiêu submodular + bảo đảm `½(1−1/e)` | Cao | Thấp | ⭐ **Trụ cột.** Biến luận văn từ "tích hợp hệ thống" thành "nghiên cứu" |
| **C2** | **Prompt tương phản** cho cặp loại dễ nhầm + chỉ số **confusable-pair accuracy** | Cao | TB | ⭐ Tấn công trực diện lỗi #1 mà chính OntoED báo cáo |
| **C3** | **Nghiên cứu thực nghiệm phê phán**: diff coverage, phân rã nguồn tri thức, đường cong ngân sách–F1 | TB | **Rất thấp** | ⭐ **An toàn nhất.** Kể cả C1/C2 cho kết quả âm, C3 vẫn đứng vững |
| **C4** | Chuyển giao xuyên ngữ bằng tri thức độc lập ngôn ngữ | TB–Cao | TB | Chỉ có nếu giữ chương đa ngôn ngữ |
| **C5** | Thẩm định ký hiệu đầu ra LLM (re-ranking theo tiên đề) | Cao | TB–Cao | Tùy chọn — chỉ làm nếu C1–C3 xong sớm |

## 3.1. ❌ Những thứ KHÔNG phải đóng góp

| Thứ | Vì sao không |
|---|---|
| **"Knowledge Verbalization"** | Đã có cả dòng công trình KG-to-text (WebNLG…). Và với LLM hiện đại, **đưa triple thô vào prompt cũng hoạt động gần như tương đương**. **Bắt buộc** phải có ablation "triple thô vs diễn ngôn hóa" — và chuẩn bị tinh thần chênh lệch rất nhỏ |
| **"Graph Retrieval / Subgraph Extraction"** | Thuật toán duyệt đồ thị chuẩn. Và trên đồ thị này thì càng không có gì để khoe (xem §3.3) |
| **Bản thân pipeline** | Nối các khối đã biết = kỹ thuật |
| **"Áp dụng LLM cho ED"** | Đã có nhiều người làm |

## 3.2. 🔧 Một lỗi kỹ thuật trong pipeline

Khối **"Graph Retrieval"** đang **gộp nhầm hai thao tác khác nhau**:

```
(1) Truy hồi LOẠI ỨNG VIÊN cho câu x     ← thu hẹp 100 loại → k loại
(2) Truy hồi TRI THỨC cho các loại đó     ← lấy fact quanh k loại
```

Hai thứ này có **input khác nhau, mục tiêu khác nhau, chỉ số đánh giá khác nhau** (`recall@k` vs `diff coverage`).

**Phải tách ra trong sơ đồ kiến trúc.** Nếu không, phản biện sẽ hỏi và bạn sẽ lúng túng.

## 3.3. Pipeline sửa lại

```
Ontology + tri thức ĐA NGUỒN (name / lex / edges / exemplar)
   ↓
[1] Truy hồi LOẠI ứng viên C(x)              → chỉ số: recall@k
   ↓
[2] Thu thập kho fact F(C)                    → hop ≤ h
   ↓
[3] ⭐ CHỌN LỌC PHÂN BIỆT CÓ NGÂN SÁCH        ← ĐÓNG GÓP NẰM Ở ĐÂY
       rel × disc × conf, greedy submodular
   ↓
[4] Diễn ngôn hóa TƯƠNG PHẢN                  → kiểm tra khứ hồi
   ↓
[5] LLM quyết định trong MỘT prompt           → khử thiên lệch vị trí
   ↓
[6] (tùy chọn) Thẩm định ký hiệu              → C5
```

**Khối [3] là khối mới, và là khối DUY NHẤT có thể gọi là đóng góp.** Các khối còn lại là hạ tầng — cần thiết, nhưng không phải nội dung nghiên cứu.

---

# 📊 CHÈN: SỐ LIỆU THỰC ĐO (chạy ngày 22/09/2026)

Nguồn: `scripts/ontology_graph_stats.py`, dựng đồ thị từ Bảng 7/8/9 của bài báo. **Không cần tải dataset.**

## Cấu trúc đồ thị

| Hạng mục | Số lượng |
|---|---|
| Subtype / Supertype | 100 / 13 |
| BEFORE | 18 |
| AFTER | 10 |
| EQUAL | 20 |
| CAUSE | 4 |
| CAUSEDBY | 5 |
| **Tổng cạnh thời gian/nhân quả** | **57** |
| CoSuper (vô hướng / có hướng) | 467 / 934 |
| SubSuper + SuperSub | 200 |
| **Tổng cạnh mức loại (có hướng)** | **1.191** |
| 🔴 **Tỉ lệ cạnh MANG THÔNG TIN** | 🔴 **4,8%** |

| Chỉ số bậc đỉnh | Giá trị |
|---|---|
| Loại **không có cạnh T/C nào** | **23 / 100 (23%)** |
| Bậc T/C trung bình | 1,14 |
| Bậc T/C trung bình (chỉ loại có cạnh) | 1,48 |
| Bậc cao nhất | `Conflict.Protest` (8) |

## Diff coverage — 467 cặp cùng supertype

| Kích thước DIFF | Số cặp | % | Lũy kế % |
|---|---|---|---|
| **0** | **51** | **10,9** | **10,9** |
| 1 | 91 | 19,5 | 30,4 |
| 2 | 156 | 33,4 | **63,8** |
| 3 | 94 | 20,1 | 83,9 |
| ≥4 | 75 | 16,1 | 100,0 |

### Cách đọc đúng hai con số này

- **10,9% cặp có diff RỖNG** — ontology nói **không gì cả** để phân biệt
- 🔴 **63,8% cặp có diff ≤ 2 cạnh** — về thực chất **không đủ để phân biệt**

> Chỉ số "diff rỗng" một mình **chưa đủ trung thực**: một cặp khác nhau đúng 1 cạnh thì trên thực tế vẫn không phân biệt được. **Con số cần trích dẫn trong luận văn là 63,8%.**

## Kiểm tra nhất quán tiên đề (L2)

| Kiểm tra | Kết quả |
|---|---|
| Thành phần EQUAL gộp > 2 loại | **2** |
| 🔴 Thành phần lớn nhất | **9 loại**: `Attack, Besieging, Conquering, Defending, Killing, Protest, Quarreling, Use-Firearm, Violence` |
| Thành phần thứ hai | 3 loại: `Body-Movement, Transport-Person, Traveling` |
| Chu trình trong đồ thị BEFORE | **0** |
| Mâu thuẫn EQUAL/BEFORE | **0** |

### ⚠️ Đính chính so với tài liệu 01

Trong tài liệu 01 tôi nêu hai nghi vấn về L2. Kết quả thực đo:

- ✅ **Sụp đổ EQUAL: XÁC NHẬN.** `transitiveOP(EQUAL)` ép 9 loại Conflict thành **một lớp tương đương** — tức `Killing` "xảy ra đồng thời" `Quarreling`. Đây là lỗi thật, dùng được.
- ❌ **Chu trình BEFORE: KHÔNG TỒN TẠI.** Đồ thị BEFORE (kể cả sau khi áp `inverseOP` và `subOP(Cause,Before)`) **phi chu trình**. Đừng viết điều này vào luận văn.

## Thống kê đường đi (liên quan G3)

| Độ dài | Số đường đi đơn |
|---|---|
| 1 | 114 |
| 2 | 148 |
| 3 | 160 |

**Cảnh báo diễn giải:** con số này bị **thổi phồng bởi các đỉnh hub**. `Conflict.Protest` một mình có bậc 8 → sinh ra `8×7 = 56` đường đi độ dài 2 chỉ riêng qua nó. Phần lớn 148 đường đi tập trung ở vài hub, còn 23% số loại thì **hoàn toàn cô lập**.

⟹ **Traversal đa bước (G3) không có đủ vật liệu để làm một đóng góp.** Giữ nó làm một chiều ablation.

---

# CÂU 4 — Phản biện sẽ đánh vào đâu

Chuẩn bị sẵn câu trả lời cho **cả 10**.

| # | Câu hỏi | Sát thương | Phòng thủ |
|---|---|---|---|
| **R1** | 🔴 *"Cải thiện đó là do LLM hay do ontology?"* | **Chí mạng** | Baseline **LLM-không-ontology**. Đóng góp đo so với baseline NÀY, không phải so với OntoED |
| **R2** | 🔴 *"Nếu nhét tri thức NGẪU NHIÊN cùng số token thì sao?"* | **Chí mạng** | Đối chứng bắt buộc. **Không có nó thì không đóng góp nào được thiết lập** |
| **R3** | *"Đây chẳng qua là RAG thôi"* | Cao | Chỉ ra `disc ≠ rel`. Ablation "chỉ `rel`" **chính là RAG** — và phải thắng nó |
| **R4** | 🔴 *"Sao không fine-tune mô hình nhỏ? OntoED chỉ là BERT"* | **Cao — hay bị bỏ quên** | Bảng so sánh **chi phí**; chuyển trận địa sang **chi phí thích ứng** (xem §4.1) |
| **R5** | *"Ontology của em gần như không có thông tin"* | Cao | **Tự nêu trước** với số liệu 4,8% / 63,8%. Biến điểm yếu thành phát hiện |
| **R6** | *"Diễn ngôn hóa đóng góp gì so với triple thô?"* | TB–Cao | Ablation bắt buộc. Nếu ≈ 0 thì **bỏ khỏi danh sách đóng góp** và nói thẳng |
| **R7** | *"ACE-2005 chắc chắn trong pretraining của LLM"* | TB | G9 — probe ghi nhớ + kiểm thử nhiễu loạn |
| **R8** | *"Chỉ một bộ dữ liệu"* | TB | Tội của OntoED. **Đừng lặp lại** — thêm tập con MAVEN hoặc ACE |
| **R9** | *"Em dùng trigger vàng, OntoED thì không"* | TB | Chốt G8 **trước khi code** |
| **R10** | *"Bảo đảm 1−1/e là cho hàm phủ, đâu phải cho F1"* | Thấp–TB | **Đúng.** Trả lời trung thực: bảo đảm nằm trên hàm mục tiêu thay thế; tính hợp lệ của surrogate được kiểm chứng thực nghiệm. **Đừng chống chế** |

## 4.1. Về R4 — câu làm sinh viên bất ngờ nhất

OntoED đạt **74,92 F1** với một BERT nhỏ, chạy mili-giây.
Nếu bạn đạt 76 F1 bằng Llama-8B với chi phí gấp 1000 lần, phản biện có quyền hỏi: **"để làm gì?"**

**Phòng thủ đúng không phải là chối, mà là CHUYỂN TRẬN ĐỊA:**

| Tình huống | OntoED | Hệ của bạn |
|---|---|---|
| Thêm loại sự kiện mới | ❌ **phải huấn luyện lại** | ✅ thêm một dòng vào ontology |
| Sang ngôn ngữ mới | ❌ **không làm được** (prototype cần instance) | ✅ đổi mẫu câu diễn ngôn hóa |
| Sửa một quan hệ sai | ❌ huấn luyện lại | ✅ sửa dữ liệu |

⟹ **Trục cạnh tranh của bạn là CHI PHÍ THÍCH ỨNG, không phải F1 tuyệt đối.**

Hãy thiết kế một thí nghiệm đo đúng trục đó: *chi phí (giờ GPU / số annotation) để hỗ trợ N loại sự kiện mới*.

---

# CÂU 5 — Có đủ mạnh cho luận văn Thạc sĩ không?

Hai câu trả lời khác nhau:

## 5.1. Pipeline như đang mô tả: **KHÔNG đủ** ⚠️

Nó sẽ **qua được** bảo vệ — hội đồng ThS thường chấp nhận đề tài tích hợp hệ thống. Nhưng:

- không có đóng góp nào để chỉ tay vào
- gần như không công bố được ở đâu
- bị hỏi R1, R2, R4 mà không có đường lui

## 5.2. Với C1 làm trụ cột: **ĐỦ, và dư** ✅

| Tiêu chí | |
|---|---|
| Phát biểu bài toán mới, không chỉ ứng dụng | ✅ |
| Có chỗ bám lý thuyết (submodularity) | ✅ hiếm trong đề tài prompting |
| Thực nghiệm phong phú, ablation rõ ràng | ✅ |
| **Kết quả âm vẫn công bố được** (nhờ C3) | ✅ quan trọng nhất về quản trị rủi ro |
| Khối lượng ~14–17 tuần | ✅ vừa tầm |

## 5.3. Trần công bố — nói thẳng

| Nơi | Khả năng |
|---|---|
| ACL / EMNLP main | ❌ **Không. Đừng nhắm.** |
| Workshop ACL/EMNLP, *SEM, LREC | ✅ Khả thi |
| PACLIC, IALP, NAACL SRW | ✅ Khả thi |
| FAIR, KSE, RIVF, tạp chí JCC/VNU | ✅ Khá chắc |

**Đó là mức hợp lý, không có gì phải ngại.** Luận văn Thạc sĩ không cần ACL main paper. Đặt kỳ vọng đúng giúp thiết kế thực nghiệm vừa sức thay vì ôm đồm rồi không xong.

---

# CÂU 6 — Cải thiện, giữ phạm vi thực tế

Người hướng dẫn tồi thì thêm việc. Tôi cắt trước.

## 6.1. ✂️ CẮT (hoặc hạ xuống "hướng phát triển")

| Cắt gì | Vì sao |
|---|---|
| **Traversal đa bước làm đóng góp** | 📊 Đã đo: 23% loại cô lập, bậc TB 1,14, đường đi tập trung ở vài hub. **Giữ làm chiều ablation** (hop 0/1/2) |
| **Xây dựng / làm giàu ontology quy mô lớn** | Tốn kém, cần chuyên gia, dễ nuốt hết thời gian. Nếu cần chỉ làm trên **tập cặp dễ nhầm** (vài chục cặp) |
| **Ràng buộc vai tham thể** | OntoEvent **không annotate argument**. Không hứa thứ mình không có dữ liệu |
| **Thẩm định ký hiệu (C5)** | Hạ xuống "làm nếu còn thời gian" — cần tập tiên đề nhất quán, mà tiên đề hiện tại đang **sai** (9 loại bị gộp EQUAL) |
| **Nhiều ngôn ngữ đích** | **Một** ngôn ngữ là đủ |

## 6.2. ➕ THÊM (rẻ, giá trị cao)

| Thêm gì | Chi phí | Vì sao |
|---|---|---|
| **Baseline LLM-không-ontology** | Rất thấp | Phòng R1. **Không thương lượng** |
| **Đối chứng tri thức ngẫu nhiên cùng ngân sách** | Rất thấp | Phòng R2. **Không thương lượng** |
| **Bảng chi phí + thí nghiệm chi phí thích ứng** | Thấp | Phòng R4 |
| **Chỉ số confusable-pair accuracy** | Thấp | Chứng minh C2 |
| **Chương đa ngôn ngữ thu gọn** (1 ngôn ngữ, ~300–500 instance) | TB | Giữ lập luận novelty mạnh nhất + giữ đúng tên đề tài |
| **Ablation "triple thô vs diễn ngôn hóa"** | Rất thấp | Phòng R6 |

## 6.3. 🔄 Giữ ontology embedding — nhưng làm CÔNG CỤ, không làm ĐÓNG GÓP

Bạn nói không muốn dùng ontology embedding làm đóng góp chính. **Tôi đồng ý.** Nhưng đừng nhầm *"không làm đóng góp"* với *"cấm dùng"*:

- dùng embedding cho **tầng truy hồi loại ứng viên** (bước [1]) — nhanh và tốt
- dùng prototype để chọn **exemplar tương phản**

Dùng nó như **hạ tầng** là hoàn toàn hợp lý.

## 6.4. Về tên đề tài

**Giữ nguyên tên đã đăng ký** — chi phí hành chính để đổi không đáng.

Nhưng **phát biểu đóng góp bên trong phải sắc hơn**. "Automatic Prompt Generation" quá rộng — cái gì chẳng sinh prompt. Trong tóm tắt và phần đóng góp, dùng:

> *"…thông qua **chọn lọc tri thức có tính phân biệt, điều kiện theo ngữ cảnh** từ ontology sự kiện"*

Tên chính thức giữ nguyên, trọng tâm khoa học được làm rõ. **Hội đồng đọc phần đóng góp, không chỉ đọc cái tên.**

---

# ✅ BA VIỆC LÀM NGAY

| | Việc | Vì sao gấp |
|---|---|---|
| **1** | ✅ **ĐÃ XONG** — đo đồ thị + diff coverage trên cạnh E-E (`scripts/out/`) | Kết quả: **4,8%** cạnh mang thông tin; **63,8%** cặp có diff ≤ 2 |
| **2** | 🔴 Chạy `lex_diff_coverage.py` sau khi tải OntoEvent | Trả lời: lexicalization có **phủ** được khoảng trống mà cạnh E-E để lại không? |
| **3** | 🔴 **Gặp GVHD** — xem `04_Tom_tat_gap_GVHD.md` | Ba điều chỉnh lệch so với đề cương đã duyệt |
| **4** | 🔴 **Chốt G8** — trigger identification hay classification-given-trigger | Quyết định toàn bộ chương kết quả; là câu R9 |

---

# PHỤ LỤC — Tệp kết quả

| Tệp | Nội dung |
|---|---|
| `scripts/ontology_graph_stats.py` | Phần A — chạy ngay, không cần dataset |
| `scripts/lex_diff_coverage.py` | Phần B — cần OntoEvent; chạy `--inspect` trước |
| `scripts/out/report_graph_stats.md` | Báo cáo đầy đủ Phần A |
| `scripts/out/empty_diff_pairs.csv` | 51 cặp có diff rỗng |
| `scripts/out/type_degrees.csv` | Bậc T/C của 100 loại |
