# Thiết kế chi tiết hướng G1 + G2
## Chọn lọc tri thức có tính phân biệt, điều kiện theo ngữ cảnh — và Sinh prompt tương phản từ Ontology sự kiện

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006
**GVHD:** PGS.TS. Trần Trọng Hiếu
**Tài liệu tiền đề:** `01_Phan_tich_OntoED_va_Khoang_trong_Nghien_cuu.md`
**Phạm vi:** tiếng Anh (giai đoạn hiện tại)

---

## 📌 Luận điểm trung tâm của tài liệu này

> **G2 không phải là phương pháp thứ hai gắn thêm vào G1.**
> **G2 chính là HÀM MỤC TIÊU làm cho bài toán chọn lọc của G1 trở nên well-posed.**

Đây là điểm mấu chốt trí tuệ của luận văn. Nếu chỉ trình bày G1 và G2 như hai kỹ thuật rời rạc, đóng góp sẽ trông vụn vặt. Nếu trình bày G2 như định nghĩa của "hữu ích" bên trong G1, đóng góp trở thành một **phát biểu bài toán mới**.

---

## ⚠️ Hai ghi chú thủ tục

**1. Tiến độ.** Kế hoạch trong đề cương kết thúc 06/2026, nhưng hiện tại đã là 09/2026 — tiến độ đã trượt. Lộ trình ở Phần 11 vì vậy được trình bày theo **thời lượng tương đối** (số tuần kể từ thời điểm bắt đầu), không theo mốc tuyệt đối. Cần thống nhất lại mốc bảo vệ với GVHD.

**2. Mâu thuẫn với đề cương §2.1.** Thiết kế trong tài liệu này **điều chỉnh** giao thức quyết định mà đề cương đã đăng ký (xem Phần 7). Đây không phải thay đổi tùy tiện — nó là hệ quả logic bắt buộc của G2. Cần báo cáo GVHD.

---

# PHẦN 1 — ĐỊNH VỊ LẠI VẤN ĐỀ

## 1.1. Cái bẫy: "sinh mô tả cho loại sự kiện"

Phản xạ tự nhiên khi nghe "sinh prompt từ ontology" là:

> *Với mỗi loại sự kiện `e`, truy vấn ontology và sinh một đoạn mô tả về `e`.*

Đây chính là cách đề cương §2.1 đang phát biểu. Và đây là **cái bẫy**: nó lặp lại **đúng sai lầm của OntoED**, chỉ khác là ở tầng văn bản thay vì tầng vector.

**Chứng minh bằng ví dụ.** Sinh mô tả từ ontology cho hai loại:

```
Robbery    → "Là loại con của Crime. Thường dẫn tới Arrest.
              Có các loại anh em: Kidnapping, Theft."

Kidnapping → "Là loại con của Crime. Thường dẫn tới Arrest.
              Có các loại anh em: Robbery, Theft."
```

Hai đoạn mô tả **khác nhau đúng một từ**. Bạn vừa chuyển một prototype không phân biệt được (OntoED) thành một đoạn văn không phân biệt được. **Không có tiến bộ nào cả.**

Đây chính xác là lỗi #1 mà OntoED tự báo cáo trong §5.2 — và nó sẽ theo bạn sang thế giới prompt nếu bạn không đổi cách phát biểu bài toán.

## 1.2. Phát biểu đúng

Đối tượng cần xây **không phải** "mô tả của loại `e`", mà là:

> ### Bằng chứng mà LLM cần để LỰA CHỌN giữa tập ứng viên `C(x)`, với điều kiện đã biết câu `x`.

Đối tượng này có hai tính chất mà OntoED hoàn toàn không có:

| Tính chất | Nghĩa | OntoED |
|---|---|---|
| **Quan hệ** (relational) | phụ thuộc vào cả tập `C`, không phải một loại đơn lẻ | ❌ prototype `P_k` xây độc lập từng loại |
| **Điều kiện đầu vào** (input-conditioned) | phụ thuộc vào câu `x` cụ thể | ❌ `P_k` giống hệt nhau cho mọi câu (L5) |

## 1.3. Hệ quả trực tiếp — và đây là tính mới

Từ phát biểu trên suy ra ngay một nguyên lý phản trực giác:

> ### 🔑 Một dữ kiện ĐÚNG, LIÊN QUAN, nhưng CHUNG cho mọi ứng viên thì có giá trị bằng 0.

Trong khi đó **một hệ thống RAG chuẩn sẽ chấm dữ kiện đó điểm CAO NHẤT**, vì nó liên quan nhất tới truy vấn.

Đây là phát biểu chính xác, gọn và có thể bảo vệ được về tính mới của G1 so với toàn bộ dòng công trình KG-augmented prompting. Hãy dùng đúng câu này trong phần đóng góp của luận văn.

---

# PHẦN 2 — HÌNH THỨC HÓA

## 2.1. Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| `x` | câu đầu vào |
| `t` | span trigger (cho trước hoặc cần nhận diện — xem quyết định G8) |
| `O = (E, R, A)` | ontology: tập loại `E`, tập cạnh có nhãn `R`, tập tiên đề `A` |
| `C(x) ⊆ E`, `\|C\| = k` | tập loại ứng viên từ tầng truy hồi (G11), **cộng thêm nhãn `None`** |
| `f` | **fact** — đơn vị tri thức nguyên tử |
| `F(e)` | tập fact gắn với loại `e` |
| `F(C) = ⋃_{e∈C} F(e)` | kho fact ứng viên |
| `S ⊆ F(C)` | tập fact được chọn |
| `B` | ngân sách token |
| `cost(f)` | độ dài token của bản diễn ngôn hóa của `f` |
| `π(x, C, S)` | prompt cuối cùng |

> **Lưu ý về nhãn `None`:** OntoED coi **mọi token** là trigger ứng viên. Trong thiết lập prompt, bắt buộc phải có lựa chọn "không phải sự kiện nào trong danh sách". Chi tiết này rất dễ bị bỏ sót và sẽ làm hỏng precision nếu quên.

## 2.2. Fact — đơn vị tri thức nguyên tử

| Loại fact | Nội dung | Nguồn | Chi phí |
|---|---|---|---|
| `f_name` | tên loại + gloss ngắn | schema | **Miễn phí** — OntoED vứt bỏ hoàn toàn (L7) |
| `f_lex` | tập từ kích hoạt điển hình `Lex(e)` | khai thác từ instance huấn luyện | Thấp |
| `f_edge` | bộ ba `(e, r, e′)` 1-hop | đồ thị ontology | Thấp |
| `f_path` | đường đi đa bước `e →r₁→ z →r₂→ e′` | traversal | TB (cầu nối sang **G3**) |
| `f_hier` | cha / anh-em | taxonomy | Thấp |
| `f_ex` | exemplar tương phản | instance gần centroid `e`, xa centroid anh-em | TB |

> ### ⚠️ Đây là thay đổi thiết kế QUAN TRỌNG so với đề cương
>
> Đề cương §2.1 giả định nguồn tri thức là **đồ thị quan hệ E-E**. Thiết kế này dùng **tri thức đa nguồn**. Lý do bắt buộc phải đổi được trình bày ở **Phần 4** — và chính thay đổi này biến hạn chế L7 thành lợi thế cạnh tranh.

## 2.3. Hàm mục tiêu

### 2.3.1. Mục tiêu lý thuyết

Chọn `S` tối đa hóa **lượng tin tương hỗ** giữa nhãn `Y` và tri thức được bơm vào:

```
u(S | x, C)  =  H(Y | x, C) − H(Y | x, C, S)  =  I(Y ; S | x, C)
```

Đây là phát biểu đúng về mặt lý thuyết thông tin: *tri thức có giá trị khi và chỉ khi nó làm giảm bất định về nhãn*. Một fact chung cho mọi ứng viên không làm thay đổi phân phối hậu nghiệm ⟹ `I = 0`.

Không tính trực tiếp được `I` mà không gọi LLM. Cần một surrogate.

### 2.3.2. Surrogate: hàm phủ theo cặp

```
U(S)  =  Σ_{i<j}  w_ij · ( 1 − (1−p)^{ n_ij(S) } )
```

| Thành phần | Nghĩa |
|---|---|
| `w_ij` | **độ dễ nhầm** của cặp `(e_i, e_j)` với câu `x` — lấy từ điểm truy hồi, hoặc ma trận nhầm lẫn tiên nghiệm học từ tập dev |
| `n_ij(S)` | số fact trong `S` **tách được** `e_i` khỏi `e_j` (tức fact đúng với **đúng một** trong hai) |
| `p ∈ (0,1)` | tham số bão hòa — fact thứ hai tách cùng một cặp có giá trị biên giảm dần |

### 2.3.3. ✅ Tính chất then chốt: `U` đơn điệu và submodular

**Đơn điệu:** thêm fact không bao giờ làm giảm `U` (mỗi số hạng đơn điệu theo `n_ij`).

**Submodular:** với `S ⊆ T` và `f ∉ T`:
```
ΔU(f | S)  ≥  ΔU(f | T)
```
vì hàm `1 − (1−p)^n` là hàm lõm theo `n`, và tổng có trọng số không âm của các hàm lõm-hợp-thành-đếm vẫn submodular.

### 2.3.4. ⟹ Bảo đảm thuật toán

> ⚠️ **Mục này đã được ĐÍNH CHÍNH.** Bản trước phát biểu rằng greedy theo tỉ lệ lợi ích/chi phí cho `1 − 1/e` dưới ràng buộc ngân sách. **Điều đó không chính xác.** Phát biểu đúng:

| Ràng buộc | Thuật toán | Bảo đảm |
|---|---|---|
| Lực lượng `\|S\| ≤ m` | greedy chuẩn | **`1 − 1/e ≈ 0,632`** — Nemhauser, Wolsey & Fisher (1978) |
| **Knapsack `c(S) ≤ B`** | greedy tỉ lệ lợi ích/chi phí **đơn thuần** | ❌ **KHÔNG có bảo đảm hằng số** — có thể tệ tùy ý |
| Knapsack | **greedy sửa đổi** = `max(` greedy tỉ lệ `,` phần tử đơn tốt nhất `)` | **`½(1 − 1/e) ≈ 0,316`** — Khuller, Moss & Naor (1999) |
| Knapsack | liệt kê bộ phận mọi tập con cỡ ≤ 3 rồi greedy | **`1 − 1/e`** — Sviridenko (2004), nhưng `O(n⁵)` |

Với `|F| ≈ 300` fact, `n⁵ ≈ 2,4 × 10¹²` ⟹ **phương án Sviridenko không chạy nổi**.

#### Khuyến nghị thực tế

```
1. Thuật toán chính : greedy sửa đổi KMN       → bảo đảm ½(1 − 1/e), chạy mili-giây
2. Tham chiếu       : ILP chính xác trên ~200 câu → báo cáo KHOẢNG CÁCH THỰC TẾ
```

Ở quy mô vài trăm biến nhị phân, bài toán phủ cực đại có ngân sách giải được chính xác bằng OR-Tools/CBC trong vài giây.

> 💡 **Điều này làm MẠNH chương lý thuyết, không làm yếu.** Bạn không phải nấp sau một cận lỏng (`0,316`). Bạn báo cáo *"greedy đạt 97,x% giá trị tối ưu trên mẫu kiểm chứng"* — một con số thật.

> Tham chiếu: Nemhauser, Wolsey & Fisher (1978); Khuller, Moss & Naor (1999), *The budgeted maximum coverage problem*; Sviridenko (2004), *A note on maximizing a submodular set function subject to a knapsack constraint*.

**Đây vẫn là chỗ bám lý thuyết của luận văn.** Rất hiếm trong các công trình prompting (vốn phần lớn là heuristic thuần). Chi tiết đầy đủ: xem `06_Hinh_thuc_hoa_bai_toan_chon_loc.md`.

### 2.3.5. 🔑 Câu tuyên bố đóng góp

> Hàm mục tiêu `U` **chỉ** thưởng cho những fact **tách biệt các ứng viên với nhau**.
>
> Nghĩa là **tính tương phản (G2) không phải một mô-đun bổ sung — nó là ĐỊNH NGHĨA của "hữu ích" trong bài toán chọn lọc (G1)**.

## 2.4. Điểm số từng fact — bản thực thi rẻ

Để chạy greedy cần tính `ΔU`, nhưng cũng cần một điểm số nền cho mỗi fact:

```
s(f | x, C)  =  rel(f, x)  ·  disc(f, C)  ·  conf(f)
```

### (a) `rel(f, x)` — độ liên quan ngữ nghĩa

```
rel(f, x) = cosine( emb(verbalise(f)), emb(x) )
```

Dùng bi-encoder rẻ (BGE, E5, hoặc sentence-transformers). **Vai trò:** ngăn việc nhét "Arrest thường xảy ra trước Trial" vào một câu nói về bão lụt.

### (b) `disc(f, C)` — độ phân biệt ⭐

```
disc(f, C) = log( |C| / |{ e ∈ C : f ∈ F(e) }| )
```

Gọi là **"ontology-IDF"**, theo đúng tinh thần inverse document frequency.

**Đây là công thức hóa trực tiếp insight Robbery/Kidnapping:**

| Tình huống | `disc` | Kết quả |
|---|---|---|
| fact gắn với 1/8 ứng viên | `log 8 = 2.08` | ⭐ ưu tiên cao nhất |
| fact gắn với 4/8 ứng viên | `log 2 = 0.69` | ưu tiên vừa |
| fact `(∗, CAUSEDBY, Arrest)` gắn với **cả 3** subtype của Crime, khi cả 3 đều trong `C` | `log 1 = 0` | ❌ **bị loại thẳng** |

**Trong khi một hệ RAG thuần relevance sẽ xếp fact cuối cùng hạng nhất.** Đây là điểm khác biệt cốt lõi, và là thứ cần chỉ ra rõ ràng nhất trong phần related work.

### (c) `conf(f)` — độ tin cậy

Lấy từ **G5**: support count của phép lifting instance→type, hoặc tiên nghiệm theo loại quan hệ từ kiểm toán thủ công (ví dụ: cạnh `CAUSE` từ TCR có precision đo được là 0.72 → `conf = 0.72`).

Đây chính là cầu nối làm cho G5 không chỉ là một chương phê phán rời rạc, mà là **một thành phần bên trong hệ thống**.

## 2.5. Phân hoạch ngân sách

Vấn đề: `disc = 0` cho mọi fact chung, nên greedy sẽ loại sạch ngữ cảnh chung. Nhưng một ít ngữ cảnh chung vẫn cần để:
- neo miền ngữ nghĩa cho LLM
- hỗ trợ quyết định nhãn `None`

**Giải pháp — chia ngân sách:**

```
B  =  B_shared  +  B_disc          (ví dụ: 20% / 80%)
```

- `B_shared`: chọn theo `rel` thuần túy (fact có `disc ≈ 0` nhưng `rel` cao)
- `B_disc`: chọn theo greedy submodular trên `U`

**Tỉ lệ này là một siêu tham số phải ablate** (xem thí nghiệm #12).

---

# PHẦN 3 — THUẬT TOÁN

## 3.1. Mã giả

```
ALGORITHM  ODPG  (Ontology-Driven Prompt Generation)

INPUT   x            : câu đầu vào
        O            : ontology
        B            : ngân sách token
        k            : kích thước tập ứng viên
        h            : giới hạn số hop
OUTPUT  π            : prompt

 1  C ← RETRIEVE(x, O, k) ∪ {None}              # G11 — báo cáo recall@k
 2  F ← ⋃_{e ∈ C} FACTS(e, hop ≤ h)             # h là tham số ablate (→ G3)
 3
 4  for each f ∈ F:
 5      rel(f)  ← cosine(emb(verbalise(f)), emb(x))
 6      disc(f) ← log(|C| / |{e ∈ C : f ∈ F(e)}|)
 7      conf(f) ← CONFIDENCE(f)                  # từ G5
 8      s(f)    ← rel(f) · disc(f) · conf(f)
 9
10  W ← CONFUSABILITY_MATRIX(C, x)               # w_ij
11
12  # --- khối ngữ cảnh chung ---
13  S_shared ← ∅
14  for f ∈ sort_by_rel({f : disc(f) ≈ 0}):
15      if cost(S_shared) + cost(f) ≤ B_shared:
16          S_shared ← S_shared ∪ {f}
17
18  # --- khối phân biệt: greedy submodular có ngân sách ---
19  S_disc ← ∅
20  while ∃ f ∈ F \ S_disc với cost(S_disc)+cost(f) ≤ B_disc:
21      f* ← argmax_f  ΔU(f | S_disc) / cost(f)
22      S_disc ← S_disc ∪ {f*}
23
24  S ← S_shared ∪ S_disc
25  π ← VERBALISE_AND_ORDER(S, x, C)             # Phần 5
26  return π
```

## 3.2. Độ phức tạp

| Bước | Chi phí |
|---|---|
| Truy hồi | 1 lượt encode câu + tìm kiếm ANN → không đáng kể |
| Tính điểm fact | `O(\|F\|)` lượt encode — **cache được toàn bộ** vì bản verbalise của fact là tĩnh |
| Greedy | `O(\|F\|²)` với `\|F\|` cỡ vài trăm → mili-giây |
| **Tổng** | **Không đáng kể so với một lượt gọi LLM** |

Điểm này quan trọng: toàn bộ tầng chọn lọc **rẻ hơn nhiều bậc độ lớn** so với chi phí LLM, nên không tạo thêm nút thắt.

## 3.3. Hai tầng: proxy rẻ và LLM-in-the-loop

| Tầng | Cách làm | Dùng khi nào |
|---|---|---|
| **(A) Proxy** | công thức `s(f)` ở §2.4 | **suy luận** — mọi câu trong tập test |
| **(B) LLM-in-the-loop** | đo dịch chuyển hậu nghiệm thật: chấm điểm có/không có fact `f`, lấy `\|ΔP(Y)\|` | chỉ trên **tập dev nhỏ**, để **hiệu chuẩn** proxy |

Tầng (B) cho ra một thí nghiệm rất đẹp và dễ bảo vệ:

> **Đo tương quan (Spearman/Kendall) giữa điểm proxy `s(f)` và lượng tin thật `I(Y; f)`.**

Nếu tương quan cao → proxy hợp lệ, và bạn có bằng chứng thực nghiệm cho thiết kế. Nếu thấp → bạn học được thành phần nào sai và sửa. **Dù kết quả thế nào cũng là nội dung công bố được.**

---

# PHẦN 4 — 🔴 KIỂM TRA THỰC TẾ (và nó buộc phải đổi thiết kế)

## 4.1. Phát hiện

Tôi đã kiểm tra chính cặp ví dụ mà OntoED nêu trong error analysis, dựa trên **Bảng 7** và **Bảng 9** của bài báo.

**Supertype `Crime` có đúng 3 subtype:**

| Subtype | #Instance |
|---|---|
| Kidnapping | 109 |
| Robbery | 70 |
| Theft | 24 |

**Bảng 9, quan hệ `CAUSEDBY`:**
```
Justice.Arrest  ←  Crime.Kidnapping
Justice.Arrest  ←  Crime.Robbery
Justice.Arrest  ←  Crime.Theft
```

**Lập bảng vùng láng giềng mức loại:**

| Loại | Cha | Anh-em | Cạnh thời gian/nhân quả |
|---|---|---|---|
| Kidnapping | Crime | {Robbery, Theft} | CAUSEDBY → Arrest |
| Robbery | Crime | {Kidnapping, Theft} | CAUSEDBY → Arrest |
| Theft | Crime | {Kidnapping, Robbery} | CAUSEDBY → Arrest |

## 4.2. ⟹ `Diff(Robbery, Kidnapping) = ∅`

> ### Đồ thị E-E của OntoEvent KHÔNG chứa bất kỳ thông tin phân biệt nào cho đúng những cặp mà G2 nhắm tới.

Đây là hệ quả trực tiếp và có thể đoán trước của **L1** (95% cạnh mức loại là taxonomy + anh-em; chỉ ~54 cạnh thời gian/nhân quả trên 100 loại).

**Nếu xây G2 chỉ trên cạnh E-E, nó sẽ thất bại — và thất bại một cách hoàn toàn dự đoán được.**

## 4.3. Lời giải: mô hình tri thức đa nguồn

Các nguồn thông tin phân biệt, xếp theo chi phí tăng dần:

### (a) Tên loại + gloss — **miễn phí** ⭐

"Robbery" vs "Kidnapping" mang ngữ nghĩa từ vựng cực mạnh mà bất kỳ LLM nào cũng nắm được. OntoED vứt bỏ hoàn toàn thông tin này (**L7**).

**Dự đoán của tôi: đây là nguồn mang lại cải thiện lớn nhất.** Hãy chuẩn bị tinh thần cho việc kết quả ablation cho thấy điều đó.

### (b) Lexicalization `Lex(e)` — **chi phí thấp** ⭐

Khai thác từ instance huấn luyện:

```
Robbery     → { rob, robbery, hold up, heist, raid }
Kidnapping  → { kidnap, abduct, hold hostage, seize, snatch }
Theft       → { steal, theft, shoplift, pilfer }
```

**Ưu điểm:**
- Hoạt động ngay cả trong few-shot (chỉ cần vài mẫu để lấy trigger)
- Phục vụ luôn cho **G8** (nhận diện trigger)
- Là hình thức "bản địa hóa" tự nhiên nếu sau này mở rộng đa ngôn ngữ (đề cương §2.2 gọi đúng tên là *trigger/lexicalizations*)

### (c) Hồ sơ vai tham thể — **không khả dụng**

OntoEvent là bộ dữ liệu **Event Detection**, không annotate argument. Phải bỏ, hoặc suy ra proxy (ví dụ: thực thể xuất hiện quanh trigger). **Đừng hứa cái này trong luận văn.**

### (d) Exemplar tương phản — **chi phí trung bình**

Chọn instance gần centroid của `e` nhất **và** xa centroid của loại anh-em nhất:

```
ex(e | e′) = argmax_{X ∈ Train(e)}  [ sim(X, P_e) − sim(X, P_{e′}) ]
```

Đây là một phương pháp chọn demonstration cho ICL — **ablate riêng**, vì nó cạnh tranh trực tiếp với contrastive-demo-selection baseline.

### (e) Gloss phân biệt do LLM sinh, thẩm định thủ công — **chi phí TB–Cao**

Cho LLM sinh định nghĩa phân biệt cho từng cặp dễ nhầm, rồi thẩm định trên một mẫu. Đây là **làm giàu ontology**, nối sang **G3** và **G10**.

## 4.4. Vì sao điều này LÀM MẠNH đóng góp

Ba lý do, cần viết rõ trong luận văn:

**1.** Nó biến **L7** từ một nhận xét phê phán thành **một cơ chế hoạt động bên trong hệ thống của bạn**. Bạn không chỉ chỉ ra OntoED bỏ phí ngữ nghĩa nhãn — bạn tận dụng nó.

**2.** Bảng ablation trở nên **giàu thông tin thật**: `name` / `+lex` / `+edges` / `+exemplar` / `+LLM-gloss`. Đây là bảng mà phản biện sẽ đọc kỹ nhất.

**3.** Nó cho ra một **phát hiện về lĩnh vực**, không chỉ về hệ thống:

> *"Đồ thị quan hệ sự kiện–sự kiện của OntoEvent không đủ để phân biệt các cặp loại dễ nhầm. Phần lớn tín hiệu phân biệt nằm ở ngữ nghĩa nhãn và lexicalization — những nguồn mà dòng công trình ontology embedding đã bỏ qua."*

Kết hợp thẳng với **G6**. Đây là loại phát hiện làm nên một luận văn đáng nhớ.

## 4.5. 🔴 Thí nghiệm bắt buộc Tuần 1

> ### ĐO ĐỘ PHỦ DIFF (diff coverage)
>
> Với mỗi cặp dễ nhầm trong OntoEvent, tính `|Diff(e_i, e_j)|` **theo từng nguồn tri thức riêng biệt**.
>
> | Cặp | edges | name | lex | exemplar |
> |---|---|---|---|---|
> | Robbery / Kidnapping | 0 (dự đoán) | ? | ? | ? |
> | Killing / Death | ? | ? | ? | ? |
> | Attack / Hostile-Encounter | ? | ? | ? | ? |
> | Protest / Quarreling | ? | ? | ? | ? |
> | … | | | | |
>
> **Bảng này quyết định toàn bộ phần còn lại của thiết kế.**
> **KHÔNG viết code hệ thống trước khi có bảng này.**

---

# PHẦN 5 — DIỄN NGÔN HÓA (Tự nhiên hóa tri thức)

## 5.1. Ba register — đều ablate được

| | Register | Mô tả | Ưu | Nhược |
|---|---|---|---|---|
| **T1** | **Template tất định** | mẫu cố định theo quan hệ:<br>`"{A} thường xảy ra trước {B}."` | Trung thực tuyệt đối, rẻ, tái lập được, **dễ bản địa hóa** (quan trọng nếu mở rộng đa ngôn ngữ) | Cứng nhắc, đơn điệu |
| **T2** | **LLM diễn giải có ràng buộc** | LLM viết lại thành văn xuôi mượt + **kiểm tra khứ hồi** | Tự nhiên hơn, LLM tiếp nhận tốt hơn | Rủi ro sai lệch tri thức gốc; tốn thêm lượt gọi |
| **T3** | **Khung tương phản** ⭐ | phát biểu vi sai tường minh giữa các ứng viên | **Cốt lõi của G2** | Đòi hỏi các ứng viên phải cùng nằm trong một prompt (→ Phần 7) |

## 5.2. Kiểm tra khứ hồi — giải pháp cho mâu thuẫn trong đề cương

Đề cương §2.2 nêu **đúng** mâu thuẫn cốt lõi:

> *"Nếu diễn đạt quá máy móc, prompt khó tạo tín hiệu đúng cho mô hình; nếu diễn giải quá tự do, tri thức gốc có thể bị sai lệch."*

…nhưng **không đưa ra cơ chế nào** để giải quyết. Đây là cơ chế:

```
triple  →  verbalise (T2)  →  câu tự nhiên  →  trích xuất lại triple  →  so khớp
```

Nếu triple trích xuất lại ≠ triple gốc ⟹ loại bỏ bản diễn ngôn hóa đó, lùi về T1.

**Báo cáo "tỉ lệ trung thực diễn ngôn hóa" (%) như một chỉ số riêng.** Rẻ, đo được, trực tiếp trả lời một vấn đề đã đăng ký trong đề cương — rất dễ bảo vệ trước hội đồng.

## 5.3. Thứ tự trình bày

LLM nhạy cảm với vị trí trong prompt (hiệu ứng primacy/recency, và "lost in the middle").

**Ablate ba chiến lược:**
- **disc-first** — fact phân biệt mạnh nhất đặt trước
- **gom theo loại** — nhóm tất cả fact của cùng một loại
- **ngẫu nhiên** — đối chứng

## 5.4. Đánh dấu tường minh phần KHÔNG phân biệt

Một lựa chọn thiết kế nhỏ nhưng thú vị và đáng ablate:

**Phương án A (lược bỏ):** không nhắc gì đến fact chung.
**Phương án B (đánh dấu):** nói thẳng cho mô hình biết cái gì *không* phân biệt được:

```
→ Dữ kiện này KHÔNG phân biệt được A, B, C.
```

Giả thuyết: phương án B ngăn LLM "bấu víu" vào bằng chứng chung và tự tin sai. Đây là một micro-contribution rẻ tiền nhưng có thể cho kết quả thú vị.

---

# PHẦN 6 — VÍ DỤ PROMPT CỤ THỂ

```
[NHIỆM VỤ]
Xác định loại sự kiện được kích hoạt bởi từ in đậm.

[CÂU]
Three men **held** the bank manager's family overnight while
demanding access to the vault.

[CÁC LOẠI ỨNG VIÊN]
(A) Crime.Kidnapping        (B) Crime.Robbery
(C) Crime.Theft             (D) Conflict.Attack
(E) None

[NGỮ CẢNH CHUNG]                                    ← B_shared, disc ≈ 0
A, B, C đều là loại con của Crime và đều thường dẫn tới Justice.Arrest.
→ Dữ kiện này KHÔNG phân biệt được A, B, C.

[DẤU HIỆU PHÂN BIỆT]                                ← B_disc, greedy submodular
• Kidnapping (A): trọng tâm là GIỮ NGƯỜI trái ý muốn.
  Trigger điển hình: kidnap, abduct, hold hostage, seize.
• Robbery (B): CHIẾM ĐOẠT TÀI SẢN bằng vũ lực/đe dọa, đối mặt nạn nhân.
  Trigger điển hình: rob, hold up, heist, raid.
• Theft (C): chiếm đoạt tài sản KHÔNG đối mặt nạn nhân.
  Trigger điển hình: steal, shoplift, pilfer.
• Attack (D): thuộc Conflict (KHÔNG thuộc Crime); gây Life.Bodily-Harm.

[TRẢ LỜI] Chỉ một chữ cái.
```

## 6.1. Truy xuất nguồn gốc từng khối

| Khối | Nguồn |
|---|---|
| `[NGỮ CẢNH CHUNG]` | `B_shared`, các fact `disc ≈ 0` nhưng `rel` cao |
| dòng "KHÔNG phân biệt được" | tùy chọn thiết kế §5.4 phương án B |
| các dòng ngữ nghĩa (A)(B)(C) | nguồn **(a)** tên + gloss — Phần 4.3 |
| các dòng "Trigger điển hình" | nguồn **(b)** lexicalization — Phần 4.3 |
| dòng (D) | **cạnh ontology thật**: `Attack CAUSE Bodily-Harm`, và khác supertype |
| lựa chọn (E) None | §2.1 |

**Điểm đáng chú ý:** trong ví dụ này, thông tin thực sự quyết định đến từ nguồn (a) và (b), **không phải từ đồ thị E-E**. Đúng như phân tích Phần 4. Đồ thị E-E chỉ đóng góp ở dòng (D) — loại bỏ một ứng viên khác miền.

---

# PHẦN 7 — GIAO THỨC QUYẾT ĐỊNH (và mâu thuẫn với đề cương)

## 7.1. Hai giao thức

| | Giao thức | Cách làm | Chi phí / câu |
|---|---|---|---|
| **P1** | **Chấm điểm từng ứng viên** | với mỗi `e ∈ C`, dựng `π(x, e)` riêng, lấy `log P(verbalizer(e) \| π)` | **k lượt gọi** |
| **P2** | **Một prompt trắc nghiệm** | toàn bộ `C` + khối tương phản trong **MỘT** prompt | **1 lượt gọi** |

## 7.2. ⚠️ Đề cương §2.1 đang chỉ định P1

Nguyên văn đề cương:

> *"với mỗi loại sự kiện ứng viên và prompt tương ứng, LLM cung cấp một thước đo 'mức độ phù hợp' giữa bối cảnh mô tả và văn bản. Loại có điểm cao nhất được chọn làm dự đoán cuối cùng."*

### Vấn đề: **P1 về mặt cấu trúc KHÔNG THỂ biểu đạt tính tương phản.**

Nếu mỗi ứng viên nằm trong một prompt riêng biệt, thì **không có gì để so sánh với cái gì**. Khối `[DẤU HIỆU PHÂN BIỆT]` ở Phần 6 đơn giản là không tồn tại được dưới P1.

> ### G2 chỉ tồn tại được dưới P2.

## 7.3. P2 còn giải quyết luôn L10

| | P1 | P2 |
|---|---|---|
| Lượt gọi LLM / câu | k (≈ 8–100) | **1** |
| Tập test ~6.000 câu, k=100 | 600.000 lượt | **6.000 lượt** |
| Vấn đề hiệu chuẩn (G7) | **nghiêm trọng** — prompt khác độ dài/cấu trúc → log-prob không so sánh được | **gần như biến mất** — mọi lựa chọn trong cùng một ngữ cảnh |
| Biểu đạt tương phản | ❌ không thể | ✅ tự nhiên |
| Thiên lệch vị trí | không có | ⚠️ **có** — cần khử |

## 7.4. Khuyến nghị

| Vai trò | Giao thức | Ghi chú |
|---|---|---|
| **Chính** | **P2** | mới, rẻ hơn ~100×, cho phép tương phản |
| **Baseline** | **P1** | chính là thiết kế đề cương — vẫn hợp lệ, và **so sánh P1 vs P2 tự nó là một kết quả** |

**Khử thiên lệch vị trí cho P2:** hoán vị thứ tự lựa chọn (hoán vị vòng) + lấy trung bình điểm số. Đây là kỹ thuật chuẩn, chi phí `m` lượt gọi với `m` nhỏ (2–4), vẫn rẻ hơn P1 rất nhiều.

## 7.5. ⚠️ Việc cần làm

**Báo cáo GVHD về điều chỉnh này.** Đây không phải thay đổi tùy tiện — nó là hệ quả logic bắt buộc của việc theo đuổi G2, và nó đồng thời giải quyết bài toán chi phí. Việc giữ P1 làm baseline đảm bảo không "phản bội" đề cương đã đăng ký.

---

# PHẦN 8 — THIẾT KẾ THỰC NGHIỆM

## 8.1. Dữ liệu

| Bộ | Vai trò |
|---|---|
| **OntoEvent** | chính — để so sánh trực tiếp với OntoED |
| **+ MAVEN hoặc ACE-2005 (tập con)** | tính hợp lệ ngoại tại — xử lý **L9#1** (OntoED chỉ chạy trên đúng bộ do họ tự tạo) |

## 8.2. Thiết lập — gương theo OntoED

| Thiết lập | Cách chia | Lưu ý |
|---|---|---|
| Overall | instance 0.8/0.1/0.1, không có loại mới | |
| Few-shot | theo loại 80/10/10, huấn luyện 1/5/10/20% | ⚠️ xem §8.3 |
| Zero-shot | theo loại, không dữ liệu instance | ⚠️ xem **L6** về rò rỉ |

### 8.3. ⚠️ Định nghĩa lại "few-shot %" cho LLM

Với OntoED, "1% dữ liệu" nghĩa là **1% dữ liệu huấn luyện gradient**.
Với LLM prompting, không có huấn luyện gradient — "1%" phải nghĩa là **số demonstration/lexicalization khả dụng**.

**Đây là hai thứ khác nhau.** Phải:
1. Định nghĩa rõ ràng trong luận văn
2. **Chạy lại OntoED dưới cùng định nghĩa** để so sánh hợp lệ

Nếu bỏ qua bước này, toàn bộ bảng few-shot của bạn sẽ bị phản biện bác.

## 8.3. Chỉ số

| Chỉ số | Vai trò |
|---|---|
| Micro F1 (Event Classification) | so sánh chính với OntoED |
| Trigger Identification F1 | tùy quyết định **G8** |
| ⭐ **Confusable-pair accuracy** | độ chính xác **giới hạn trên các cặp khó**: Robbery/Kidnapping, Killing/Death, Attack/Hostile-Encounter, Protest/Quarreling, Cure/Recovering, Getting/Receiving…<br>**Đây là chỉ số chứng minh G2 hoạt động.** Trình bày như một đóng góp đánh giá riêng. |
| ⭐⭐ **Đường cong ngân sách token ↔ F1** | **HÌNH CHỦ ĐẠO CỦA LUẬN VĂN.**<br>trục x = số token tri thức bơm vào; trục y = F1; mỗi đường = một chiến lược chọn lọc.<br>**Một hình này biện minh cho toàn bộ G1.** |
| Recall@k của tầng truy hồi | trần hiệu năng (G11) |
| Tỉ lệ trung thực diễn ngôn hóa | §5.2 |
| Tương quan proxy ↔ lượng tin thật | §3.3 tầng (B) |

## 8.4. Lưới ablation

| # | Cấu hình | Kiểm chứng điều gì |
|---|---|---|
| 1 | Không tri thức (chỉ tên loại) | sàn dưới |
| 2 | 🔴 **Fact NGẪU NHIÊN, cùng ngân sách token** | **ĐỐI CHỨNG TỐI QUAN TRỌNG** — chứng minh gain đến từ *ĐÚNG* tri thức chứ không phải *NHIỀU* token. **Không có thí nghiệm này, đóng góp không được thiết lập.** |
| 3 | Toàn bộ fact, không ngân sách | hiệu ứng nhiễu (distractor) — dự kiến **GIẢM** hiệu năng, và đó là kết quả có giá trị |
| 4 | Chỉ `rel` (bỏ `disc`) | **= RAG chuẩn.** Đây là đối thủ khái niệm trực tiếp của G1 |
| 5 | Chỉ `disc` (bỏ `rel`) | tách vai trò hai thành phần |
| 6 | Đầy đủ `rel × disc × conf` + greedy submodular | hệ thống **G1** |
| 7 | + khối tương phản T3 | hệ thống **G1 + G2** |
| 8 | Nguồn tri thức: `name` / `+lex` / `+edges` / `+exemplar` / `+LLM-gloss` | ⭐ nối với Phần 4 và **G6** |
| 9 | Độ sâu hop 0 / 1 / 2 | cầu nối sang **G3** |
| 10 | Register T1 / T2 / T3 | diễn ngôn hóa |
| 11 | Thứ tự: disc-first / gom loại / ngẫu nhiên | hiệu ứng vị trí |
| 12 | Tỉ lệ `B_shared : B_disc` | phân hoạch ngân sách |
| 13 | Có / không đánh dấu tường minh phần không phân biệt | §5.4 |
| 14 | P1 vs P2 | giao thức quyết định |
| 15 | Greedy submodular vs top-k theo `s(f)` | có đáng dùng greedy không |

## 8.5. Baseline bắt buộc

| # | Baseline | Vai trò |
|---|---|---|
| 1 | **OntoED tái lập** | so sánh với công trình gốc |
| 2 | LLM zero-shot thuần | sàn dưới |
| 3 | **LLM + prompt thủ công được tối ưu kỹ** | đề cương §2.2 nêu đúng đây là yêu cầu công bằng |
| 4 | **kNN demonstration ICL** | đối thủ mạnh nhất không dùng ontology |
| 5 | **Contrastive demonstration selection** | cạnh tranh trực tiếp với nguồn (d) |
| 6 | Prompt chỉ có tên loại | tách bạch đóng góp của **L7** |
| 7 | 🔴 **Prompt tri thức ngẫu nhiên, cùng ngân sách** | (trùng ablation #2 — nhấn mạnh lại vì tối quan trọng) |

## 8.6. Mô hình

Đề cương §2.2 yêu cầu rõ:

> *"hành vi phản hồi của các họ mô hình không đồng nhất; một giao thức tương tác tốt cần khái quát, không phụ thuộc chặt vào một mô hình cụ thể"*

**Tối thiểu 2 họ mô hình khác nhau, dùng mô hình mở** (cần logprob cho P1):

- Llama-3.1-8B-Instruct
- Qwen2.5-7B hoặc 14B-Instruct
- *(tùy chọn)* một mô hình lớn qua API làm trần hiệu năng

## 8.7. Kiểm định thống kê

- **Bootstrap có cặp** trên tập test, báo cáo khoảng tin cậy 95%
- **McNemar test** cho so sánh phân lớp có cặp

> OntoED không báo cáo kiểm định nào ngoài ±std (**L9#3**), và chênh lệch zero-shot 0.04 điểm của họ nằm sâu trong nhiễu. **Việc bạn làm đúng phần này là một điểm khác biệt rõ rệt.**

---

# PHẦN 9 — ĐỊNH VỊ SO VỚI CÔNG TRÌNH LIÊN QUAN

Đây là những câu hỏi phản biện chắc chắn sẽ hỏi. Chuẩn bị sẵn câu trả lời.

| Dòng công trình | Ví dụ | Khác biệt của bạn |
|---|---|---|
| **RAG / KG-augmented prompting** | KAPING, StructGPT, KG-RAG | Họ truy hồi theo **độ liên quan với truy vấn**; bạn chọn theo **độ phân biệt trong tập nhãn ứng viên**. **Hàm mục tiêu khác hẳn** — một fact liên quan nhất có thể có giá trị 0. Nói thẳng điều này. |
| **Label-semantics / definition-based** | DEGREE, X-Gear, prompt kèm định nghĩa nhãn | Họ dùng mô tả **tĩnh, per-label**; bạn dùng mô tả **điều kiện theo đầu vào, tương phản, có ngân sách** |
| **Demonstration selection cho ICL** | kNN-ICL, diverse selection, contrastive demo selection | Họ chọn **ví dụ**; bạn chọn **fact từ cấu trúc ký hiệu**. → Bắt buộc đưa vào làm baseline |
| **OntoED và dòng ontology embedding** | OntoED, ZSEE, PathLM | embedding ⟶ **chọn lọc tường minh + diễn ngôn hóa**; thêm trục **khả diễn giải / truy vết** mà họ hoàn toàn không có (**L8**) |
| **Prompt optimization** | APE, OPRO, DSPy | Họ **tìm kiếm** văn bản prompt bằng phản hồi LLM; bạn **suy dẫn** prompt từ cấu trúc ký hiệu kèm **bảo đảm tổ hợp** (`½(1−1/e)` lý thuyết + khoảng cách ILP đo được) |

## 9.1. ⚠️ Yêu cầu trung thực học thuật

Đã có công trình về **mô tả nhãn mang tính phân biệt** trong phân lớp văn bản nói chung, và về **chọn lọc tri thức** trong KGQA.

**Tính mới của bạn nằm ở TỔ HỢP:**
> dẫn xuất từ ontology sự kiện
> **+** chọn lọc submodular có ngân sách với bảo đảm xấp xỉ
> **+** áp dụng cho Event Detection ít tài nguyên
> **+** chỉ số đánh giá confusable-pair

Hãy viết đúng như vậy trong phần related work. **Hội đồng đánh giá cao sự trung thực hơn nhiều so với tuyên bố quá tay** — và một tuyên bố quá tay bị phát hiện sẽ làm hỏng cả buổi bảo vệ.

---

# PHẦN 10 — RỦI RO VÀ GIẢM THIỂU

| # | Rủi ro | Mức | Giảm thiểu |
|---|---|---|---|
| R1 | 🔴 **Diff rỗng đúng ở các cặp nhắm tới** (Phần 4 — đã xác nhận trên OntoEvent) | **Cao** | Mô hình tri thức đa nguồn; **đo diff coverage ngay Tuần 1** trước khi viết code hệ thống |
| R2 | Gain chủ yếu đến từ lexicalization chứ không từ ontology | TB–Cao | Đó là **một PHÁT HIỆN, không phải thất bại** — báo cáo thẳng (nối **G6**). Nhưng nó làm yếu câu chuyện ontology → dự phòng bằng bước làm giàu ontology, nguồn (e) |
| R3 | Recall@k của truy hồi thấp → chặn trần hệ thống | TB | Báo cáo recall@k; tinh chỉnh `k`; chạy thí nghiệm **oracle candidate** (giả định truy hồi hoàn hảo) làm cận trên |
| R4 | Chi phí tính toán | TB | P2 một lượt gọi; cache embedding fact; lấy mẫu tập test kèm khoảng tin cậy |
| R5 | Nhiễm dữ liệu (LLM đã thấy ACE/Wikipedia) | TB | **G9** |
| R6 | Khối tương phản cho kết quả âm | TB | Đóng khung toàn bộ quanh **đường cong ngân sách–F1**; kết quả âm vẫn công bố được nếu đối chứng #2 sạch |
| R7 | Greedy submodular không hơn top-k đơn giản | TB | Ablation #15 đã dự trù; nếu không hơn, phần lý thuyết vẫn giữ giá trị như một khung phát biểu bài toán |
| R8 | Thiên lệch vị trí trong P2 làm nhiễu kết quả | Thấp–TB | Ensemble hoán vị vòng; báo cáo độ lệch giữa các hoán vị |

---

# PHẦN 11 — LỘ TRÌNH

*(thời lượng tương đối, kể từ thời điểm bắt đầu)*

| GĐ | Thời lượng | Công việc | 🚦 Cổng kiểm soát |
|---|---|---|---|
| **0** | 1–2 tuần | Tải OntoEvent (`github.com/231sm/Reasoning_In_EE`) + tái lập OntoED | Khớp được số liệu Bảng 4 của bài báo? |
| **1** | 🔴 **1 tuần** | **Thống kê đồ thị + đo diff coverage theo từng nguồn tri thức** | **QUYẾT ĐỊNH: đồ thị E-E có đủ dùng không?** |
| **2** | 1 tuần | Ablation nguồn tri thức ngay trên OntoED (**G6**) | Biết nên đầu tư công sức vào đâu |
| **3** | 2 tuần | Tầng truy hồi + báo cáo recall@k (**G11**) | Recall@8 ≥ 90%? Nếu không, tăng `k` |
| **4** | 3–4 tuần | **ODPG v1**: fact store, `rel/disc/conf`, greedy submodular, register T1 | **Đường cong ngân sách–F1 đầu tiên** |
| **5** | 2–3 tuần | Khối tương phản T3 + giao thức P2 + khử thiên lệch vị trí | Confusable-pair accuracy có tăng không? |
| **6** | 2 tuần | Hiệu chuẩn (**G7**) + chạy lưới ablation đầy đủ | **Bảng kết quả chính** |
| **7** | 2 tuần | Kiểm định thống kê + kiểm soát nhiễm dữ liệu (**G9**) | |
| **8** | — | Viết luận văn | |

**Tổng: ~14–17 tuần cho phần thực nghiệm.**

## 11.1. 🚦 Cổng 1 là quan trọng nhất

Nếu diff coverage trên cạnh E-E ≈ 0 (**tôi dự đoán là vậy**), bạn chuyển ngay sang thiết kế đa nguồn mà **không mất công xây nhầm hệ thống trong 4 tuần**.

Đây là lý do Cổng 1 phải đứng trước mọi việc viết code hệ thống.

---

# PHẦN 12 — BA ĐÓNG GÓP (phát biểu cuối)

### Đóng góp 1 — Phát biểu bài toán

**Sinh prompt từ ontology như một bài toán chọn lọc tri thức có ngân sách, điều kiện theo đầu vào**, với hàm mục tiêu phủ-theo-cặp submodular; greedy sửa đổi cho bảo đảm `½(1 − 1/e)` dưới ràng buộc ngân sách, kèm khoảng cách tới tối ưu ILP đo được thực nghiệm.

> **Tính tương phản là HÀM MỤC TIÊU, không phải heuristic.**

### Đóng góp 2 — Phương pháp

**Mô hình tri thức đa nguồn** (name / lex / edges / exemplar / gloss) **+ khối prompt tương phản** cho các cặp loại dễ nhầm, kèm:
- kiểm tra trung thực khứ hồi (§5.2)
- giao thức quyết định chung một prompt P2 (§7)

### Đóng góp 3 — Nghiên cứu thực nghiệm phê phán

- **Diff coverage** của ontology sự kiện (Phần 4.5)
- **Phân rã nguồn tri thức** (ablation #8, nối G6)
- **Đường cong ngân sách–F1** (chỉ số §8.3)
- **Confusable-pair accuracy** như một cách đánh giá ED ít tài nguyên **sát với chỗ mô hình thực sự thất bại**

---

# PHỤ LỤC — DANH SÁCH KIỂM TRA TRƯỚC KHI VIẾT CODE

- [ ] Đã tải và chạy được OntoEvent + mã nguồn OntoED
- [ ] Đã chốt quyết định **G8** (trigger identification hay classification-given-trigger)
- [ ] Đã báo GVHD về điều chỉnh giao thức P1 → P2 (§7.5)
- [ ] Đã báo GVHD về phạm vi đa ngôn ngữ (xem tài liệu 01)
- [ ] Đã hoàn thành **bảng diff coverage** (§4.5) — 🔴 **chặn mọi việc tiếp theo**
- [ ] Đã định nghĩa rõ "few-shot %" nghĩa là gì cho LLM (§8.3)
- [ ] Đã chốt danh sách cặp dễ nhầm để tính confusable-pair accuracy
- [ ] Đã xác nhận ngân sách tính toán đủ cho lưới ablation (15 cấu hình × 2 mô hình × 3 thiết lập)
