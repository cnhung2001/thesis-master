# Kiến trúc hệ thống ODPG
## Ontology-Driven Prompt Generation for Multilingual Low-Resource Event Detection

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006
**Ngày:** 23/09/2026
**Tài liệu tiền đề:** `01` (phân tích) · `02` (thiết kế G1+G2) · `03` (thẩm định) · `scripts/out/` (số liệu Cổng 1)

---

## 🎯 Nguyên tắc thiết kế

Kiến trúc này bị ràng buộc bởi **số liệu thực đo**, không phải bởi mong muốn:

| Ràng buộc đo được | Hệ quả kiến trúc |
|---|---|
| Chỉ **4,8%** cạnh mức loại mang thông tin thời gian/nhân quả | ❌ **Không** đặt trọng lượng lên traversal. Traversal là phụ trợ, không phải trục chính |
| **23/100** loại không có cạnh T/C nào | ❌ Không thể giả định mọi loại đều có tri thức đồ thị |
| **63,8%** cặp dễ nhầm có diff ≤ 2 cạnh | ✅ **Bắt buộc** tri thức đa nguồn |
| `Conflict` có 18 subtype → 153 cặp CoSuper | ✅ Phải **gom** CoSuper thành một fact, không bung ra 17 fact |
| 100 loại × ~6.000 câu test | ✅ Bắt buộc thu hẹp ứng viên + một prompt duy nhất |

> **Tối ưu cho: tính mới × tính khả thi. KHÔNG tối ưu cho độ phức tạp.**

---

# PHẦN 1 — ĐẶC TẢ VÀO/RA

## 1.1. Đầu vào

### Đầu vào trực tuyến (mỗi lần suy luận)

| Ký hiệu | Kiểu | Mô tả | Bắt buộc |
|---|---|---|---|
| `x` | `str` | Câu đầu vào | ✅ |
| `t` | `(start, end)` | Span trigger | ⚠️ tùy quyết định **G8** |
| `L` | `str` | Mã ngôn ngữ đích (`en` / `vi`) | ✅ |
| `ctx` | `List[Event]` | Các sự kiện đã phát hiện trong cùng văn bản | ⬜ tùy chọn (dùng cho L1e và L7) |

### Đầu vào ngoại tuyến (cấu hình một lần)

| Ký hiệu | Mô tả | Nguồn |
|---|---|---|
| `O_schema` | 13 supertype / 100 subtype | Bảng 7–8 bài báo |
| `O_edges` | 57 cạnh thời gian/nhân quả | Bảng 9 bài báo |
| `O_axioms` | subOP / inverseOP / transitiveOP | §3.5 bài báo (⚠️ cần sửa, xem L0e) |
| `D_train` | Instance huấn luyện | OntoEvent (tỉ lệ thay đổi theo kịch bản few-shot) |
| `Gloss[L]` | Định nghĩa ngắn mỗi loại, theo ngôn ngữ | **Tự xây** — L0b |
| `Tmpl[L]` | Bảng mẫu câu diễn ngôn hóa theo ngôn ngữ | **Tự xây** — L4 |

### Siêu tham số

| Ký hiệu | Ý nghĩa | Giá trị mặc định |
|---|---|---|
| `k` | Số loại ứng viên giữ lại | 8 |
| `B` | Ngân sách token cho khối tri thức | 400 |
| `ρ` | Tỉ lệ `B_shared : B` | 0,2 |
| `h` | Giới hạn số hop khi duyệt | 1 |
| `p` | Tham số bão hòa của hàm phủ | 0,7 |
| `m` | Số hoán vị khử thiên lệch vị trí | 3 |

## 1.2. Đầu ra

```python
@dataclass
class EDOutput:
    label:       str            # 'Super.Sub' hoặc 'None'
    trigger:     Optional[Span] # nếu làm ED đầu-cuối (G8 phương án a)
    confidence:  float          # đã hiệu chuẩn
    # --- phần truy vết: đây LÀ sản phẩm XAI mà đề cương §1.3 cam kết ---
    selected_facts: List[Fact]  # S — tri thức đã dùng để ra quyết định
    prompt:         str         # π — prompt chính xác đã gửi cho LLM
    candidates:     List[str]   # C(x) — tập ứng viên + điểm truy hồi
    budget_used:    int         # số token tri thức thực dùng
```

> **Điểm quan trọng:** `selected_facts` không phải log gỡ lỗi. Nó là **lời giải thích của hệ thống** — thứ mà OntoED **về nguyên tắc không thể cung cấp** (hạn chế L8). Phải thiết kế nó như một đầu ra hạng nhất.

---

# PHẦN 2 — SƠ ĐỒ KIẾN TRÚC TỔNG THỂ

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                      NGOẠI TUYẾN  —  chạy một lần                         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                           ║
║   Bảng 7/8/9      D_train        Tên loại      Cặp anh-em    Tiên đề      ║
║       │              │               │              │            │        ║
║       ▼              ▼               ▼              ▼            ▼        ║
║  ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐  ┌──────────┐  ║
║  │  L0a    │   │   L0c    │   │   L0b    │   │   L0d    │  │   L0e    │  ║
║  │ Schema  │   │   Lex    │   │  Gloss   │   │ Exemplar │  │  Axiom   │  ║
║  │ loader  │   │  miner   │   │ builder  │   │ indexer  │  │  repair  │  ║
║  │         │   │ (TF-ICF) │   │(LLM+人)  │   │(centroid)│  │          │  ║
║  └────┬────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘  └────┬─────┘  ║
║       └─────────────┴──────────────┴──────────────┘             │        ║
║                            │                                    │        ║
║                            ▼                                    ▼        ║
║              ╔═════════════════════════╗              ╔═══════════════╗  ║
║              ║      FACT STORE         ║              ║  AXIOM SET    ║  ║
║              ║  id │ type │ kind │     ║              ║  (đã sửa)     ║  ║
║              ║  payload │ cost │ conf  ║              ╚═══════╤═══════╝  ║
║              ╚═══════════╤═════════════╝                      │          ║
╚══════════════════════════╪══════════════════════════════════╪═══════════╝
                           │                                  │
╔══════════════════════════╪══════════════════════════════════╪═══════════╗
║                    TRỰC TUYẾN  —  mỗi câu                   │           ║
╠══════════════════════════╪══════════════════════════════════╪═══════════╣
║                          │                                  │           ║
║   câu x ────────┬────────┤                                  │           ║
║                 │        │                                  │           ║
║                 ▼        ▼                                  │           ║
║      ┌──────────────────────────────┐                       │           ║
║      │  L1  CANDIDATE RETRIEVAL     │                       │           ║
║      │  dense ⊕ BM25 ⊕ ontology-prior│                      │           ║
║      │  ─────────────────────────── │                       │           ║
║      │  chỉ số:  recall@k            │                       │           ║
║      └───────────────┬──────────────┘                       │           ║
║                      │  C(x) = {e₁ … e_k} ∪ {None}          │           ║
║                      ▼                                      │           ║
║      ┌──────────────────────────────┐                       │           ║
║      │  L2  FACT ASSEMBLY           │                       │           ║
║      │  duyệt hop ≤ h               │                       │           ║
║      │  GOM CoSuper thành 1 fact    │                       │           ║
║      └───────────────┬──────────────┘                       │           ║
║                      │  F(C)                                │           ║
║                      ▼                                      │           ║
║  ╔═══════════════════════════════════════════════════════╗  │           ║
║  ║  L3   DISCRIMINATIVE SELECTION          ★★★★★         ║  │           ║
║  ║  ───────────────────────────────────────────────────  ║  │           ║
║  ║   s(f) = rel(f,x) · disc(f,C) · conf(f)               ║  │           ║
║  ║   U(S) = Σ w_ij·(1−(1−p)^n_ij(S))    ← submodular     ║  │           ║
║  ║   greedy theo ΔU/cost,  B = B_shared + B_disc         ║  │           ║
║  ║   ───────────────────────  ĐÓNG GÓP KHOA HỌC CHÍNH    ║  │           ║
║  ╚═══════════════════════╤═══════════════════════════════╝  │           ║
║                          │  S = S_shared ∪ S_disc           │           ║
║                          ▼                                  │           ║
║      ┌──────────────────────────────┐                       │           ║
║      │  L4  VERBALIZATION           │◄── Tmpl[L]            │           ║
║      │  T1 template │ T3 contrastive│                       │           ║
║      │  + kiểm tra khứ hồi          │                       │           ║
║      └───────────────┬──────────────┘                       │           ║
║                      ▼                                      │           ║
║      ┌──────────────────────────────┐                       │           ║
║      │  L5  PROMPT ASSEMBLY         │                       │           ║
║      │  6 khối, thứ tự disc-first   │                       │           ║
║      └───────────────┬──────────────┘  π                    │           ║
║                      ▼                                      │           ║
║      ┌──────────────────────────────┐                       │           ║
║      │  L6  LLM DECISION            │                       │           ║
║      │  P2 một prompt + hoán vị ×m  │                       │           ║
║      └───────────────┬──────────────┘                       │           ║
║                      │  phân phối trên C                    │           ║
║                      ▼                                      ▼           ║
║      ┌──────────────────────────────────────────────┐                   ║
║      │  L7  SYMBOLIC VERIFICATION      (tùy chọn)   │                   ║
║      │  kiểm tra nhất quán + xếp hạng lại           │                   ║
║      └───────────────┬──────────────────────────────┘                   ║
║                      ▼                                                  ║
║      ┌──────────────────────────────────────────────┐                   ║
║      │  L8  OUTPUT + TRACE                          │                   ║
║      │  ŷ · conf · S (giải thích) · π · budget      │                   ║
║      └──────────────────────────────────────────────┘                   ║
╚═════════════════════════════════════════════════════════════════════════╝
```

---

# PHẦN 3 — ĐẶC TẢ TỪNG THÀNH PHẦN

Ký hiệu: **ĐPT** = độ phức tạp cài đặt (ước lượng người-tuần) · **TĐ** = tác động kỳ vọng tới kết quả

---

## L0 — Xây dựng Kho Tri thức *(ngoại tuyến)*

### L0a · Schema Loader

| | |
|---|---|
| **Mục đích** | Nạp 100 loại, 13 supertype, 57 cạnh T/C, sinh quan hệ CoSuper |
| **Thuật toán** | Không có gì phức tạp — đọc bảng, dựng `dict`/`adjacency` |
| **Đầu ra** | `types`, `super_of`, `subs_of`, `edges` |
| **ĐPT** | **0,2 tuần** — ✅ **ĐÃ XONG** (`scripts/ontology_graph_stats.py`) |
| **TĐ** | Hạ tầng |

### L0b · Gloss Builder ⭐

| | |
|---|---|
| **Mục đích** | Sinh định nghĩa ngắn (1–2 câu) cho mỗi loại, theo từng ngôn ngữ. **Đây là nguồn tri thức mà OntoED bỏ phí hoàn toàn (L7)** |
| **Ứng viên thuật toán** | **(a)** Viết tay 100 gloss — ~3–4 giờ, chất lượng cao nhất, hoàn toàn khả thi<br>**(b)** Tra FrameNet/WordNet theo tên loại — tự động nhưng phủ không đủ<br>**(c)** LLM sinh + người rà soát — nhanh, chất lượng tốt<br>**(d)** LLM sinh gloss **phân biệt theo cặp** cho các cặp dễ nhầm |
| **Khuyến nghị** | **(c) cho toàn bộ 100 loại + (d) cho ~50 cặp khó nhất + người rà soát toàn bộ** |
| **Đa ngôn ngữ** | Dịch 100 gloss sang tiếng Việt + rà soát — chi phí rất thấp |
| **ĐPT** | **0,5 tuần** |
| **TĐ** | 🔴 **RẤT CAO** — dự đoán đây là nguồn mang cải thiện lớn nhất |

### L0c · Lexicalization Miner ⭐

| | |
|---|---|
| **Mục đích** | Với mỗi loại, trích tập từ kích hoạt **có tính phân biệt** từ `D_train` |
| **Thuật toán** | Đếm bề mặt trigger → chuẩn hóa (lemma, lowercase) → chấm điểm **TF-ICF**:<br>`score(w,e) = tf(w,e) · log(N_types / df_types(w))`<br>Giữ top-`n` (n ≈ 5) |
| **Ghi chú thiết kế** | 💡 **Dùng lại đúng nguyên lý `disc` ở tầng từ vựng.** Từ `said` xuất hiện ở 20 loại → ICF thấp → loại. Từ `abduct` chỉ ở `Kidnapping` → ICF cao → giữ |
| **Chế độ few-shot** | Với 1% dữ liệu vẫn lấy được vài trigger/loại. Cần báo cáo **độ phủ lexicalization theo tỉ lệ dữ liệu** |
| **Chế độ zero-shot** | ❌ Không có dữ liệu → **phải lùi về L0b**. Đây là ràng buộc thiết kế quan trọng |
| **Đa ngôn ngữ** | ❌ Không có dữ liệu tiếng Việt → lùi về L0b, hoặc để LLM sinh trigger tiếng Việt từ gloss |
| **ĐPT** | **0,5 tuần** — script `lex_diff_coverage.py` đã có khung |
| **TĐ** | 🔴 **RẤT CAO** trong few-shot · ⚠️ **Bằng 0** trong zero-shot |

### L0d · Exemplar Indexer

| | |
|---|---|
| **Mục đích** | Với mỗi cặp anh-em `(e, e′)`, chọn instance đại diện nhất cho `e` và **xa** `e′` nhất |
| **Thuật toán** | `ex(e \| e′) = argmax_{X ∈ Train(e)} [ sim(X, P_e) − sim(X, P_{e′}) ]`<br>với `P_e` = centroid embedding của loại `e` |
| **Ghi chú** | 💡 Đây là chỗ **tái sử dụng prototype của OntoED như một CÔNG CỤ** — hợp lý, không mâu thuẫn với việc không lấy embedding làm đóng góp |
| **ĐPT** | **0,5 tuần** |
| **TĐ** | Trung bình — cần ablate riêng vì cạnh tranh trực tiếp với baseline contrastive-demo-ICL |

### L0e · Axiom Repair

| | |
|---|---|
| **Mục đích** | Sửa tập tiên đề trước khi dùng cho L7 |
| **Vấn đề đã đo** | `transitiveOP(EQUAL)` gộp **9 loại** `Conflict` thành một lớp tương đương (`Killing` ≡ `Quarreling`) |
| **Phương án sửa** | **(a)** Bỏ `transitiveOP(EQUAL)` — đơn giản nhất<br>**(b)** Tách `EQUAL` thành `SIMULTANEOUS` (bắc cầu) và `OVERLAPS` (không bắc cầu) — đúng theo đại số khoảng Allen<br>**(c)** Giữ nguyên nhưng chặn bao đóng ở độ sâu 1 |
| **Khuyến nghị** | **(b)** nếu làm L7; **(a)** nếu không |
| **ĐPT** | **0,3 tuần** |
| **TĐ** | Chỉ cần thiết nếu làm L7. Nhưng bản thân **phát hiện lỗi này** đã là nội dung của C3 |

---

## Cấu trúc FACT STORE

```
┌──────┬────────────────────┬───────────┬──────────────────────────────┬──────┬──────┐
│  id  │       type         │   kind    │           payload            │ cost │ conf │
├──────┼────────────────────┼───────────┼──────────────────────────────┼──────┼──────┤
│ f001 │ Crime.Robbery      │ name      │ "Robbery"                    │   2  │ 1.00 │
│ f002 │ Crime.Robbery      │ gloss     │ "Chiếm đoạt tài sản bằng vũ  │  18  │ 0.95 │
│      │                    │           │  lực, đối mặt nạn nhân"      │      │      │
│ f003 │ Crime.Robbery      │ lex       │ ["rob","hold up","heist"]    │   9  │ 0.88 │
│ f004 │ Crime.Robbery      │ hier      │ parent = Crime               │   5  │ 1.00 │
│ f005 │ Crime.Robbery      │ cosuper   │ siblings = {Kidnapping,Theft}│   8  │ 1.00 │  ← GOM
│ f006 │ Crime.Robbery      │ edge      │ (in, CAUSEDBY, Justice.Arrest)│  11 │ 0.72 │
│ f007 │ Crime.Robbery      │ exemplar  │ "Two men robbed the store…"  │  14  │ 0.80 │
└──────┴────────────────────┴───────────┴──────────────────────────────┴──────┴──────┘
     ▲                                                                    ▲      ▲
     │                                                                    │      │
  khóa duy nhất                              độ dài token (cho ngân sách) │  độ tin cậy
                                                                    (từ G5: audit)
```

**Ba quyết định thiết kế quan trọng ở bảng này:**

1. **`cost` là cột hạng nhất.** Mọi fact đều biết mình "đắt" bao nhiêu → bài toán ngân sách mới phát biểu được.
2. **`conf` là cột hạng nhất.** Kết quả kiểm toán chất lượng quan hệ (G5) chảy thẳng vào công thức chọn lọc — G5 không còn là một chương phê phán rời rạc.
3. **`cosuper` được GOM thành một fact duy nhất** (`f005`), không bung ra 17 fact riêng. Nếu không, `Conflict.Attack` sẽ sinh 17 fact anh-em và ăn sạch ngân sách bằng thông tin vô dụng.

---

## L1 — Candidate Retrieval *(trực tuyến)*

| | |
|---|---|
| **Mục đích** | Thu hẹp 100 loại → `k` ≈ 8. **Chặn trần toàn hệ thống**, và là điều kiện để bài toán chạy nổi (hạn chế L10) |
| **Đầu vào** | `x`, biểu diễn loại |
| **Đầu ra** | `C(x)` có xếp hạng, kèm điểm → dùng luôn làm ma trận độ dễ nhầm `W` cho L3 |

### Ứng viên thuật toán

| | Chiến lược | Ưu | Nhược | Zero-shot? |
|---|---|---|---|---|
| **(a)** | **Dense bi-encoder** — mã hóa `x`; mã hóa loại bằng `name + gloss + top-lex`; cosine top-k | Nhanh, mạnh | Cần embedding model | ✅ (dùng name+gloss) |
| **(b)** | **BM25** trên tập lexicalization | 💡 **Rất mạnh cho ED** vì trigger vốn là hiện tượng từ vựng | Sập khi không có dữ liệu | ❌ |
| **(c)** | **Hybrid RRF** của (a)+(b) | Bù trừ nhau | Thêm một tham số | ✅ suy biến về (a) |
| **(d)** | **Prototype OntoED** | Tái dùng công trình gốc | Cần huấn luyện | ❌ |
| **(e)** | **Ontology prior** — nếu văn bản đã có sự kiện `e′` được phát hiện, cộng điểm cho các loại nối với `e′` qua `O` | 💡 **Đây là chỗ DUY NHẤT mà cấu trúc đồ thị thực sự có ích** | Cần xử lý theo văn bản, không theo câu | ✅ |

> ### 🔧 Khuyến nghị: **(c) hybrid RRF làm chính, cộng (e) như một thành phần cộng điểm**
>
> Và phải **suy biến êm**: khi không có `D_train` (zero-shot / ngôn ngữ mới), hệ tự lùi về nhánh dense chỉ dùng `name + gloss`.

| | |
|---|---|
| **Chỉ số bắt buộc** | `recall@k` với k ∈ {1, 3, 5, 8, 10, 20} |
| **Thí nghiệm bắt buộc** | **Oracle candidate** — giả định truy hồi hoàn hảo → cho cận trên của toàn hệ thống. Nếu khoảng cách oracle–thực tế lớn, đầu tư vào L1 có lợi hơn L3 |
| **ĐPT** | **1,5 tuần** |
| **TĐ** | 🔴 **RẤT CAO** — recall@k thấp thì mọi thứ phía sau vô nghĩa |

---

## L2 — Fact Assembly *(trực tuyến)*

| | |
|---|---|
| **Mục đích** | Thu thập `F(C)` — kho fact ứng viên cho tập `C(x)` |

### Chiến lược duyệt đồ thị

Đây là chỗ số liệu Cổng 1 quyết định thiết kế:

```
             ┌────────────────────────────────────────────┐
             │  Với mỗi e ∈ C(x):                         │
             └────────────────────────────────────────────┘
                                │
     ┌──────────────────────────┼──────────────────────────┐
     ▼                          ▼                          ▼
┌─────────┐              ┌─────────────┐            ┌──────────────┐
│ hop 0   │              │   hop 1     │            │   hop 2      │
│ name    │              │ cạnh T/C    │            │ CHỈ qua      │
│ gloss   │              │ cha         │            │ cạnh T/C     │
│ lex     │              │ anh-em(GOM) │            │ (KHÔNG qua   │
│ exemplar│              │             │            │  CoSuper)    │
└─────────┘              └─────────────┘            └──────────────┘
  luôn bật                 mặc định bật              mặc định TẮT
```

**Vì sao cấm hop-2 qua CoSuper:** `Conflict` có 18 subtype. Đi 2 hop qua CoSuper từ `Attack` chạm tới toàn bộ 17 anh-em rồi từ đó lan tiếp → bùng nổ tổ hợp bằng thông tin vô dụng.

**Vì sao hop-2 mặc định tắt:** đã đo — bậc T/C trung bình 1,14; đường đi độ dài 2 tập trung ở vài hub (`Conflict.Protest` bậc 8 sinh ~56 đường đi một mình). Hop-2 sẽ cho ít giá trị mà tốn ngân sách.

| | |
|---|---|
| **ĐPT** | **0,5 tuần** |
| **TĐ** | Trung bình — chủ yếu là hạ tầng cho L3 |

---

## L3 — Discriminative Selection ★ *(trực tuyến)*

> ### ĐÂY LÀ ĐÓNG GÓP KHOA HỌC CHÍNH. Xem Phần 6 để biết lý do.

| | |
|---|---|
| **Mục đích** | Chọn `S ⊆ F(C)` tối đa hóa khả năng phân biệt các ứng viên, dưới ràng buộc ngân sách `B` |

### Sơ đồ bên trong

```
   F(C)                     C(x) + điểm truy hồi
     │                              │
     ▼                              ▼
┌──────────────────┐        ┌─────────────────────┐
│ CHẤM ĐIỂM FACT   │        │ MA TRẬN DỄ NHẦM  W  │
│                  │        │   w_ij từ điểm      │
│ rel  = cos(       │        │   truy hồi / ma     │
│   emb(verb(f)),  │        │   trận nhầm lẫn     │
│   emb(x))        │        │   tiên nghiệm       │
│                  │        └──────────┬──────────┘
│ disc = log(|C| / │                   │
│   |{e: f∈F(e)}|) │◄── "ontology-IDF" │
│                  │                   │
│ conf = từ G5     │                   │
└────────┬─────────┘                   │
         │                             │
         ├──────────────┬──────────────┘
         ▼              ▼
 ┌───────────────┐  ┌──────────────────────────────────────┐
 │ B_shared      │  │  B_disc — GREEDY SUBMODULAR          │
 │ (ρ·B ≈ 20%)   │  │                                      │
 │               │  │  U(S)=Σ w_ij·(1−(1−p)^{n_ij(S)})     │
 │ top-rel trong │  │                                      │
 │ nhóm disc ≈ 0 │  │  lặp: f* = argmax ΔU(f|S) / cost(f)  │
 │               │  │                                      │
 │ → neo miền,   │  │  KMN: ½(1−1/e) + đo gap ILP        │
 │   hỗ trợ None │  │           dưới ràng buộc knapsack    │
 └───────┬───────┘  └──────────────────┬───────────────────┘
         └──────────────┬──────────────┘
                        ▼
                S = S_shared ∪ S_disc
```

### Ứng viên thuật toán — và đây chính là lưới ablation

| | Chiến lược | Vai trò trong luận văn |
|---|---|---|
| **(a)** | Top-k theo `rel` | ⚠️ **= RAG chuẩn.** Đối thủ khái niệm trực tiếp — phải thắng nó |
| **(b)** | Top-k theo `s = rel·disc·conf` | Kiểm tra: greedy có đáng không, hay chỉ cần chấm điểm? |
| **(c)** | **Greedy submodular trên `U`** | ⭐ Phương pháp đề xuất |
| **(d)** | MMR (maximal marginal relevance) | Đa dạng nhưng **không** phân biệt — baseline làm rõ khác biệt "đa dạng ≠ phân biệt" |
| **(e)** | **ILP chính xác** trên mẫu nhỏ | 💡 **Đo khoảng cách thực tế của greedy so với tối ưu.** Chạy trên ~200 câu, dùng OR-Tools. Làm mạnh hẳn chương lý thuyết |
| **(f)** | Ngẫu nhiên cùng ngân sách | 🔴 **ĐỐI CHỨNG TỐI QUAN TRỌNG** |

| | |
|---|---|
| **Độ phức tạp tính toán** | `O(\|F\|²)` với `\|F\|` ~ vài trăm → mili-giây. **Không đáng kể so với một lượt gọi LLM** |
| **ĐPT** | **2,5 tuần** |
| **TĐ** | 🔴 **RẤT CAO** — đây là toàn bộ luận điểm |

---

## L4 — Verbalization *(trực tuyến)*

| | |
|---|---|
| **Mục đích** | Biến `S` thành văn bản tự nhiên, và **biểu đạt sự tương phản** |

### Ba register

```
T1  TEMPLATE TẤT ĐỊNH
    (A, BEFORE, B)  →  Tmpl[L]["BEFORE"].format(A, B)
                       en: "{A} typically occurs before {B}."
                       vi: "{A} thường xảy ra trước {B}."
    ✅ trung thực tuyệt đối  ✅ bản địa hóa 1 dòng  ❌ cứng nhắc

T2  LLM DIỄN GIẢI CÓ RÀNG BUỘC
    triple → LLM viết lại → KIỂM TRA KHỨ HỒI → so khớp
                                    │
                              ┌─────┴─────┐
                           khớp        không khớp
                              │             │
                            giữ        lùi về T1
    ✅ tự nhiên hơn  ❌ tốn lượt gọi  ❌ rủi ro sai lệch

T3  KHUNG TƯƠNG PHẢN                          ★ hiện thực hóa mục tiêu của L3
    diff(e_i, e_j) → phát biểu vi sai
    "Cả A và B đều dẫn tới Arrest.
     Khác biệt: A nhấn mạnh giữ người; B nhấn mạnh chiếm đoạt tài sản."
```

### Bảng mẫu câu — cơ chế xuyên ngữ

```
Tmpl = {
  "en": { "BEFORE":"{A} typically occurs before {B}.",
          "CAUSE" :"{A} typically causes {B}.",
          "PARENT":"{A} is a kind of {B}.",
          "LEX"   :"Typical triggers: {W}.", ... },
  "vi": { "BEFORE":"{A} thường xảy ra trước {B}.",
          "CAUSE" :"{A} thường gây ra {B}.",
          "PARENT":"{A} là một loại của {B}.",
          "LEX"   :"Từ kích hoạt điển hình: {W}.", ... },
}
```

> 💡 **Đây chính là cơ chế xuyên ngữ, và nó rất nhỏ gọn:** ontology độc lập ngôn ngữ, chỉ bảng mẫu câu (~10 dòng) và gloss (100 câu) cần bản địa hóa. So sánh với OntoED — **không có đường nào** để chuyển prototype sang ngôn ngữ không có instance.

| | |
|---|---|
| **Chỉ số** | Tỉ lệ trung thực khứ hồi (%) |
| **Ablation bắt buộc** | **Triple thô vs T1** — nếu chênh lệch ≈ 0 thì **bỏ verbalization khỏi danh sách đóng góp** và nói thẳng |
| **ĐPT** | **1,5 tuần** |
| **TĐ** | Trung bình (T1/T2) · **Cao** (T3) |

---

## L5 — Prompt Assembly *(trực tuyến)*

### Cấu trúc 6 khối cố định

```
┌─────────────────────────────────────────────────┐
│ ① NHIỆM VỤ        chỉ dẫn, cố định               │
├─────────────────────────────────────────────────┤
│ ② CÂU             x, trigger được đánh dấu       │
├─────────────────────────────────────────────────┤
│ ③ ỨNG VIÊN        (A)…(k) + (None)               │
├─────────────────────────────────────────────────┤
│ ④ NGỮ CẢNH CHUNG  ← S_shared  (disc ≈ 0)         │
│                   + đánh dấu "KHÔNG phân biệt"   │
├─────────────────────────────────────────────────┤
│ ⑤ DẤU HIỆU PHÂN BIỆT  ← S_disc, T3               │
│                        thứ tự: disc giảm dần     │
├─────────────────────────────────────────────────┤
│ ⑥ ĐỊNH DẠNG TRẢ LỜI   một chữ cái                │
└─────────────────────────────────────────────────┘
```

| Chính sách | Ứng viên | Ablate |
|---|---|---|
| Thứ tự khối ⑤ | disc-first / gom theo loại / ngẫu nhiên | ✅ |
| Đánh dấu phần không phân biệt | có / không | ✅ |
| Tỉ lệ `B_shared : B_disc` | 0 / 0,2 / 0,4 | ✅ |

| | |
|---|---|
| **ĐPT** | **0,5 tuần** |
| **TĐ** | Trung bình — nhưng hiệu ứng vị trí có thể lớn hơn bạn nghĩ |

---

## L6 — LLM Decision *(trực tuyến)*

### Hai giao thức

```
P1  CHẤM ĐIỂM TỪNG ỨNG VIÊN            P2  MỘT PROMPT TRẮC NGHIỆM ★
    (= thiết kế đề cương §2.1)

    x + e₁ → π₁ → LLM → score₁             x + {e₁…e_k} → π → LLM → phân phối
    x + e₂ → π₂ → LLM → score₂
      ⋮                                     ┌──────────────────────────┐
    x + e_k → π_k → LLM → score_k           │ hoán vị vòng thứ tự × m  │
                                            │ → lấy trung bình         │
    ✅ chuẩn, dễ hiểu                        └──────────────────────────┘
    ❌ k lượt gọi  (~100×)
    ❌ điểm KHÔNG so sánh được               ✅ 1 lượt gọi
       giữa các prompt khác độ dài           ✅ tương phản biểu đạt được
    ❌ KHÔNG biểu đạt được tương phản         ⚠️ thiên lệch vị trí → khử bằng hoán vị
```

| | |
|---|---|
| **Khuyến nghị** | **P2 làm chính · P1 làm baseline** (so sánh P1 vs P2 tự nó là một kết quả) |
| **Hiệu chuẩn** | P1: PMI / contextual calibration (Zhao et al. 2021) · P2: ensemble hoán vị |
| **Mô hình** | ≥ 2 họ, mô hình mở (cần logprob cho P1): Llama-3.1-8B-Instruct, Qwen2.5-7B/14B-Instruct |
| **ĐPT** | **1,5 tuần** |
| **TĐ** | 🔴 **RẤT CAO** (P2 quyết định cả chi phí lẫn khả năng tương phản) |

---

## L7 — Symbolic Verification *(tùy chọn)*

| | |
|---|---|
| **Mục đích** | Kiểm tra dự đoán đối chiếu tiên đề **trong ngữ cảnh toàn văn bản**, xếp hạng lại |
| **Kiểm tra** | nhất quán cha-con · rời nhau (disjointness) · trật tự thời gian so với sự kiện khác cùng văn bản |
| **Điều kiện tiên quyết** | ⚠️ **Phải chạy L0e trước** — tiên đề hiện tại đang sai (9 loại bị gộp EQUAL) |
| **ĐPT** | **2 tuần** |
| **TĐ** | Trung bình |
| **Trạng thái** | ⬜ **TÙY CHỌN** — chỉ làm nếu L0–L6 xong sớm |

---

## L8 — Output & Trace

| | |
|---|---|
| **Mục đích** | Xuất `(ŷ, conf, S, π, budget)`. **`S` là lời giải thích của hệ thống** |
| **Ghi chú** | Đây là sản phẩm trả lời cam kết XAI ở đề cương §1.3, và là thứ OntoED **về nguyên tắc không thể có** (L8). Thiết kế như đầu ra hạng nhất, không phải log |
| **ĐPT** | **0,3 tuần** |
| **TĐ** | Thấp về F1 · **Cao về giá trị luận văn** |

---

# PHẦN 4 — KIẾN TRÚC TỐI GIẢN VẪN CÔNG BỐ ĐƯỢC

```
╔═══════════════════════════════════════════════════════════════════╗
║          ODPG-MIN   —   6 thành phần, ~8 người-tuần               ║
╚═══════════════════════════════════════════════════════════════════╝

 NGOẠI TUYẾN
 ┌──────────┐   ┌──────────┐   ┌──────────┐
 │   L0a    │   │   L0b    │   │   L0c    │      ✂️ BỎ: L0d, L0e
 │  Schema  │   │  Gloss   │   │   Lex    │
 └────┬─────┘   └────┬─────┘   └────┬─────┘
      └──────────────┴──────────────┘
                     ▼
              ╔═════════════╗
              ║ FACT STORE  ║   4 kind: name · gloss · lex · edge
              ╚══════╤══════╝
 ─────────────────────┼──────────────────────────────────────────────
 TRỰC TUYẾN           │
                      ▼
      x ──►  ┌─────────────────┐
             │ L1  dense + BM25│   ✂️ BỎ: ontology-prior (e)
             │     hybrid RRF  │
             └────────┬────────┘
                      ▼  C(x), k=8
             ┌─────────────────┐
             │ L2  hop ≤ 1     │   ✂️ BỎ: hop-2
             │     gom CoSuper │
             └────────┬────────┘
                      ▼  F(C)
        ╔═════════════════════════════╗
        ║ L3  greedy submodular   ★   ║   ← GIỮ NGUYÊN, không cắt
        ║     rel × disc × conf       ║
        ╚══════════════╤══════════════╝
                       ▼  S
             ┌─────────────────┐
             │ L4  T1 + T3     │   ✂️ BỎ: T2 (LLM paraphrase)
             └────────┬────────┘
                      ▼
             ┌─────────────────┐
             │ L5  6 khối      │
             └────────┬────────┘
                      ▼
             ┌─────────────────┐
             │ L6  P2 + hoán vị│   ✂️ BỎ: P1 (giữ làm baseline sau)
             └────────┬────────┘
                      ▼
                ŷ + S (vết)          ✂️ BỎ: L7
```

## Vì sao bản tối giản này VẪN công bố được

| Điều kiện công bố | Bản tối giản có đáp ứng? |
|---|---|
| Phát biểu bài toán mới | ✅ L3 còn nguyên |
| Chỗ bám lý thuyết | ✅ submodularity + `½(1−1/e)` (KMN) + gap ILP |
| Lưới ablation đầy đủ | ✅ (a)(b)(c)(d)(f) đều chạy được trong L3 |
| Đối chứng then chốt | ✅ random-knowledge, LLM-no-ontology |
| Nghiên cứu thực nghiệm (C3) | ✅ diff coverage đã xong; phân rã nguồn chạy được |
| Kết quả âm vẫn dùng được | ✅ nhờ C3 |

## Phân bổ công sức

| Thành phần | Người-tuần | Ghi chú |
|---|---|---|
| L0a | 0,2 | ✅ đã xong |
| L0b Gloss | 0,5 | |
| L0c Lex | 0,5 | |
| L1 Retrieval | 1,5 | |
| L2 Assembly | 0,5 | |
| **L3 Selection** ★ | **2,5** | **đừng cắt** |
| L4 Verbalization | 1,0 | T1+T3 |
| L5 Prompt | 0,5 | |
| L6 LLM | 1,5 | |
| L8 Trace | 0,3 | |
| **Tổng** | **~9 người-tuần** | chưa tính thực nghiệm & viết |

---

# PHẦN 5 — DÒNG DỮ LIỆU CHI TIẾT (ví dụ chạy)

```
INPUT  x = "Three men **held** the bank manager's family overnight
            while demanding access to the vault."

 ┌── L1 ────────────────────────────────────────────────────────┐
 │  dense: Kidnapping .81 │ Robbery .78 │ Attack .55 │ …         │
 │  BM25 : Kidnapping .90 │ Besieging .40 │ Robbery .35 │ …      │
 │  RRF  → C = [Kidnapping, Robbery, Theft, Attack, Besieging,   │
 │              Hostile-Encounter, Terrorism, Violence, None]    │
 └───────────────────────────────────────────────────────────────┘
                              ▼
 ┌── L2 ────────────────────────────────────────────────────────┐
 │  F(C) = 41 fact                                               │
 │     name 8 · gloss 8 · lex 8 · hier 8 · cosuper 4 · edge 5    │
 └───────────────────────────────────────────────────────────────┘
                              ▼
 ┌── L3 ────────────────────────────────────────────────────────┐
 │  disc(f) cho fact (∗,CAUSEDBY,Arrest):                        │
 │      gắn với Kidnapping, Robbery, Theft → 3/9 ứng viên        │
 │      disc = log(9/3) = 1.10   ← vẫn có ích ở đây!             │
 │  disc(f) cho fact parent=Crime:                               │
 │      cũng 3/9 → 1.10                                          │
 │  disc(f) cho lex["abduct","hold hostage"]:                    │
 │      chỉ Kidnapping → log(9/1) = 2.20  ★ cao nhất             │
 │                                                               │
 │  B = 400 → B_shared = 80, B_disc = 320                        │
 │  S_shared = [cosuper-Crime, edge-CAUSEDBY-Arrest]      78 tok │
 │  S_disc   = [lex-Kidnap, gloss-Kidnap, lex-Robbery,           │
 │              gloss-Robbery, lex-Theft, gloss-Attack]  311 tok │
 └───────────────────────────────────────────────────────────────┘
                              ▼
 ┌── L4 + L5 ───────────────────────────────────────────────────┐
 │  [NGỮ CẢNH CHUNG]                                             │
 │  A, B, C đều là loại con của Crime và đều dẫn tới Arrest.     │
 │  → KHÔNG phân biệt được A, B, C.                              │
 │                                                               │
 │  [DẤU HIỆU PHÂN BIỆT]                                         │
 │  • Kidnapping (A): GIỮ NGƯỜI trái ý muốn.                     │
 │    Trigger: kidnap, abduct, hold hostage, seize.              │
 │  • Robbery (B): CHIẾM ĐOẠT TÀI SẢN bằng vũ lực, đối mặt.      │
 │    Trigger: rob, hold up, heist, raid.                        │
 │  • Theft (C): chiếm đoạt KHÔNG đối mặt. Trigger: steal…       │
 │  • Attack (D): thuộc Conflict, gây Bodily-Harm.               │
 └───────────────────────────────────────────────────────────────┘
                              ▼
 ┌── L6 ────────────────────────────────────────────────────────┐
 │  3 hoán vị → trung bình → P(A)=.71 P(B)=.19 P(D)=.04 …        │
 └───────────────────────────────────────────────────────────────┘
                              ▼
 OUTPUT  label="Crime.Kidnapping"  conf=0.71
         S = [f-lex-Kidnap, f-gloss-Kidnap, …]   ← lời giải thích
```

> ⚠️ **Lưu ý về ví dụ này:** `disc` của fact `CAUSEDBY-Arrest` = 1,10 chứ không phải 0, vì tập ứng viên có 9 phần tử trong đó chỉ 3 loại `Crime`. `disc` chỉ bằng 0 khi **mọi** ứng viên đều mang fact đó. Điều này cho thấy `disc` phụ thuộc vào `C(x)` — tức phụ thuộc vào L1 — nên **chất lượng truy hồi ảnh hưởng gián tiếp lên chất lượng chọn lọc**. Đây là một tương tác cần nêu trong luận văn.

---

# PHẦN 6 — THÀNH PHẦN NÀO LÀ ĐÓNG GÓP KHOA HỌC CHÍNH?

## 6.1. Trả lời: **L3 — Discriminative Selection**

## 6.2. Ba tầng vai trò

```
        ┌────────────────────────────────────────────────┐
        │  L0  MULTI-SOURCE FACT STORE                   │
        │      vai trò: ĐIỀU KIỆN CẦN                    │
        │      không có nó → L3 không có gì để chọn      │
        │      (đã chứng minh: diff cạnh E-E ≈ 0)        │
        └────────────────────┬───────────────────────────┘
                             │
        ┌────────────────────▼───────────────────────────┐
        │  L3  DISCRIMINATIVE SELECTION          ★★★★★   │
        │      vai trò: ĐÓNG GÓP KHOA HỌC                │
        │      phát biểu bài toán mới + hình thức hóa    │
        └────────────────────┬───────────────────────────┘
                             │
        ┌────────────────────▼───────────────────────────┐
        │  L4  CONTRASTIVE VERBALIZATION                 │
        │      vai trò: BỀ MẶT BIỂU ĐẠT                  │
        │      là nơi mục tiêu của L3 hiện ra thành chữ  │
        └────────────────────────────────────────────────┘

        L1, L2, L5, L6, L8  →  HẠ TẦNG (cần thiết, không phải đóng góp)
        L7                  →  TÙY CHỌN
```

## 6.3. Vì sao là L3 chứ không phải thành phần khác

| Thành phần | Vì sao **không** phải đóng góp chính |
|---|---|
| **L1** Retrieval | Truy hồi dense/BM25/hybrid là kỹ thuật IR chuẩn. Quan trọng, nhưng đã có sẵn |
| **L2** Traversal | 📊 Đã đo: 4,8% cạnh mang thông tin, 23% loại cô lập. **Không có gì để khoe** |
| **L4** Verbalization | KG-to-text đã có cả một dòng công trình. Và với LLM hiện đại, triple thô cũng gần tương đương |
| **L5** Prompt assembly | Lắp ghép chuỗi |
| **L6** LLM decision | P2 là trắc nghiệm — mọi người đều làm |
| **L7** Verification | Tính mới cao, nhưng rủi ro cao và phụ thuộc vào việc sửa tiên đề. Để dành |
| **L0** Fact store | Là **điều kiện cần**, và là một **đóng góp kỹ thuật** — nhưng "gom nhiều nguồn tri thức lại" tự nó chưa phải phát biểu khoa học |

## 6.4. Vì sao L3 **là** đóng góp

| Tiêu chí của một đóng góp khoa học | L3 đáp ứng thế nào |
|---|---|
| **Phát biểu bài toán mới** | Chọn tri thức theo *tính phân biệt trong tập ứng viên*, không theo *độ liên quan với truy vấn* — đây là hàm mục tiêu mà RAG/KG-prompting chưa dùng |
| **Nguyên lý phản trực giác, kiểm chứng được** | *"Một dữ kiện đúng, liên quan, nhưng chung cho mọi ứng viên có giá trị bằng 0"* |
| **Hình thức hóa được** | Hàm phủ theo cặp, chứng minh submodular, greedy sửa đổi KMN `½(1−1/e)`, khoảng cách ILP đo được |
| **Không thể đạt bằng phương pháp cũ** | Phép trung bình vector **về mặt toán học** không biểu đạt được sự khác biệt. Đây là lập luận cấu trúc, không phải lập luận thực nghiệm |
| **Giải thích được lỗi đã biết** | Trực tiếp giải thích và xử lý lỗi #1 mà chính OntoED báo cáo |
| **Ablate được sạch sẽ** | (a) rel-only = RAG · (d) MMR = đa dạng · (f) random = đối chứng · (e) ILP = đo khoảng cách greedy |
| **Có ích ngoài phạm vi luận văn** | Bất kỳ bài toán phân lớp nào dùng LLM với nhãn có cấu trúc đều dùng lại được |

## 6.5. Câu phát biểu đóng góp (dùng trong tóm tắt luận văn)

> Chúng tôi phát biểu lại việc khai thác tri thức ontology cho phát hiện sự kiện thành một **bài toán chọn lọc có ràng buộc ngân sách, điều kiện theo đầu vào**, trong đó giá trị của một mảnh tri thức được đo bằng **khả năng phân biệt các loại sự kiện ứng viên** thay vì độ liên quan với văn bản. Hàm mục tiêu đề xuất là đơn điệu submodular, cho phép thuật toán tham lam sửa đổi đạt xấp xỉ `½(1−1/e)` dưới ràng buộc ngân sách, với khoảng cách tới tối ưu được đo trực tiếp bằng ILP. Khác với các phương pháp nhúng ontology, cách tiếp cận này biểu đạt được **sự khác biệt giữa các loại sự kiện** — điều mà biểu diễn bằng trung bình vector không thể làm — và do đó xử lý trực tiếp lớp lỗi mà các công trình trước tự báo cáo là chưa giải quyết được.

---

# PHẦN 7 — MA TRẬN TỔNG HỢP

| Thành phần | Mục đích | ĐPT (người-tuần) | TĐ lên F1 | Tính mới | Trong bản MIN? |
|---|---|---|---|---|---|
| L0a Schema | nạp ontology | 0,2 ✅ | hạ tầng | – | ✅ |
| **L0b Gloss** | định nghĩa loại | 0,5 | 🔴 rất cao | thấp | ✅ |
| **L0c Lex** | từ kích hoạt phân biệt | 0,5 | 🔴 rất cao* | thấp–TB | ✅ |
| L0d Exemplar | ví dụ tương phản | 0,5 | TB | TB | ❌ |
| L0e Axiom repair | sửa tiên đề sai | 0,3 | – | TB | ❌ |
| **L1 Retrieval** | 100 → k | 1,5 | 🔴 rất cao | thấp | ✅ |
| L2 Assembly | gom fact | 0,5 | TB | thấp | ✅ |
| **L3 Selection** ★ | **chọn lọc phân biệt** | **2,5** | 🔴 **rất cao** | **🔴 cao** | ✅ |
| L4 Verbalization | tri thức → chữ | 1,0–1,5 | TB | thấp–TB | ✅ |
| L5 Prompt | lắp prompt | 0,5 | TB | thấp | ✅ |
| **L6 LLM** | ra quyết định | 1,5 | 🔴 rất cao | thấp | ✅ |
| L7 Verification | kiểm tra ký hiệu | 2,0 | TB | 🔴 cao | ❌ |
| L8 Trace | giải thích | 0,3 | – | TB | ✅ |

\* **Cảnh báo:** L0c có tác động rất cao trong few-shot nhưng **bằng 0 trong zero-shot và trong ngôn ngữ đích không có dữ liệu**. Nếu lexicalization hóa ra là nguồn tín hiệu chính, thì **chuyển giao xuyên ngữ sẽ mất đi tín hiệu chính đó** và hiệu năng sẽ tụt mạnh. Đây là một rủi ro thật, và cũng là một **phát hiện đáng công bố dù kết quả theo chiều nào**.

---

# PHẦN 8 — VIỆC TIẾP THEO

| | Việc | Điều kiện |
|---|---|---|
| ✅ | Cổng 1 phần A — thống kê đồ thị + diff coverage cạnh E-E | xong |
| 🔴 | Cổng 1 phần B — diff coverage trên lexicalization | cần tải OntoEvent |
| 🔴 | **Viết 100 gloss (L0b)** — ~4 giờ, làm được ngay, không chờ gì cả | không có |
| 🔴 | Chốt **G8** | cần ý kiến GVHD |
| ⬜ | Dựng L1 + đo recall@k + thí nghiệm oracle-candidate | sau Cổng 1B |
| ⬜ | Dựng L3 | sau L1 |
