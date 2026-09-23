# Hình thức hóa bài toán Chọn lọc Tri thức có tính Phân biệt
## Discriminative Knowledge Selection under a Budget Constraint

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006
**Ngày:** 23/09/2026
**Vai trò trong luận văn:** đây là **Chương lý thuyết** — chương biến đề tài từ "tích hợp hệ thống" thành "nghiên cứu"
**Tài liệu liên quan:** `02` (thiết kế) · `05` (kiến trúc) · `scripts/out/` (số liệu Cổng 1)

> **Phạm vi tài liệu này:** chỉ bài toán chọn lọc. Không bàn về LLM, prompt, hay mô hình hạ nguồn.

---

## ⚠️ ĐÍNH CHÍNH QUAN TRỌNG

Tài liệu này **sửa** một phát biểu sai đã xuất hiện ở các tài liệu `02`, `03`, `04`, `05`:

> ❌ **Sai:** *"Thuật toán tham lam theo tỉ lệ lợi ích/chi phí cho bảo đảm `1 − 1/e` dưới ràng buộc ngân sách."*

Phát biểu đúng ở **§5.2**. Các tài liệu trên **đã được cập nhật**. Nếu bạn đã trích dẫn con số `1 − 1/e` cho ràng buộc knapsack ở bất kỳ đâu (slide, báo cáo, email gửi thầy), **cần sửa lại**.

---

# PHẦN 1 — BƯỚC TRỪU TƯỢNG HÓA THEN CHỐT

## 1.1. Một fact là một PHÉP KIỂM TRA trên không gian nhãn

Đây là bước quyết định toàn bộ phần còn lại của chương. Với mỗi fact `f`, định nghĩa **ngoại diên** (extension / support):

```
σ(f)   = { e ∈ E : f đúng với e }          ngoại diên toàn cục
σ_C(f) = σ(f) ∩ C                          ngoại diên hạn chế trên tập ứng viên
```

Khi đó **một fact không phải là "thông tin về loại `e`"**. Nó là **một phép phân hoạch nhị phân của tập ứng viên**:

```
                    C = { e₁, e₂, …, e_k }
                              │
                          fact f
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
          σ_C(f)                       C \ σ_C(f)
     (các loại f ĐÚNG)             (các loại f SAI)
```

⟹ **Chọn tập fact = chọn tập phép kiểm tra để phân biệt các giả thuyết.**

## 1.2. Vì sao bước này quan trọng

Bài toán vừa được đưa về một họ bài toán **đã có tên và có lý thuyết** trong tài liệu:

| Tên | Nguồn |
|---|---|
| Test selection / Hypothesis disambiguation | lý thuyết quyết định |
| Minimum Test Cover | Garey & Johnson |
| Equivalence Class Determination (EC²) | Golovin, Krause & Ray, NIPS 2010 |
| Tiêu chí chia nhánh cây quyết định | Breiman et al. (CART), Quinlan (ID3) |
| Budgeted Maximum Coverage | Khuller, Moss & Naor, 1999 |

> 💡 **Lợi ích chiến lược:** hàm mục tiêu của bạn sẽ **không bị coi là tùy tiện**. Đây là phòng thủ mạnh nhất mà một chương lý thuyết ThS có thể có.

---

# PHẦN 2 — ĐỊNH NGHĨA CHÍNH THỨC

## 2.1. Ký hiệu

| Ký hiệu | Định nghĩa |
|---|---|
| `E` | vũ trụ loại sự kiện, `\|E\| = N` |
| `x` | quan sát đầu vào |
| `C = C(x) ⊆ E`, `\|C\| = k` | **tập ứng viên**, kèm nhãn `None` |
| `Y` | biến ngẫu nhiên trên `C` — nhãn đúng |
| `q(e) = P(Y = e \| x)` | tiên nghiệm từ tầng truy hồi, `Σ_{e∈C} q(e) = 1` |
| `F(e)` | tập fact gắn với loại `e` |
| `F(C) = ⋃_{e∈C} F(e)` | **kho fact ứng viên**, `\|F(C)\| = n` |
| `c(f) > 0` | chi phí (số token) của fact `f` |
| `γ(f) ∈ (0,1]` | độ tin cậy của fact `f` |
| `S ⊆ F(C)` | tập fact được chọn |
| `B` | ngân sách |

## 2.2. Ràng buộc ngân sách

```
c(S) = Σ_{f ∈ S} c(f)  ≤  B
```

Đây là ràng buộc **knapsack**, không phải ràng buộc lực lượng. Sự phân biệt này quyết định bảo đảm xấp xỉ (§5.2) và thường bị nhầm.

## 2.3. Định nghĩa: fact có tính phân biệt

```
f TÁCH ĐƯỢC cặp (eᵢ, eⱼ)   ⟺   | σ_C(f) ∩ {eᵢ, eⱼ} | = 1
```

Ký hiệu chỉ báo: `sep(f, i, j) ∈ {0, 1}`.

> **Định nghĩa.** Fact `f` được gọi là **phân biệt** (discriminative) đối với `C` nếu
> `0 < |σ_C(f)| < k`, tức nó tách được ít nhất một cặp.

## 2.4. Hai trường hợp suy biến

```
|σ_C(f)| = k   →  f đúng với MỌI ứng viên   →  tách 0 cặp   →  GIÁ TRỊ BẰNG 0
|σ_C(f)| = 0   →  f ∉ F(C)                  →  không xét
```

> ### 🔑 Trường hợp thứ nhất là nguyên lý trung tâm của luận văn
>
> **Một dữ kiện ĐÚNG, LIÊN QUAN, nhưng CHUNG cho mọi ứng viên có giá trị bằng 0** — trong khi hệ thống truy hồi theo độ liên quan sẽ chấm nó điểm **cao nhất**.
>
> Giờ đây nó không còn là trực giác. Nó là một **định nghĩa**.

---

# PHẦN 3 — DUYỆT LẠI CÁC KHÁI NIỆM LIÊN QUAN

| Khái niệm | Quan hệ với bài toán | Dùng được gì · Cạm bẫy |
|---|---|---|
| **TF-IDF** | `disc(f,C) = log(k / \|σ_C(f)\|)` **chính xác là IDF**, với "văn bản" = loại ứng viên, "từ" = fact. Gọi là **ICF** (inverse candidate frequency) | ✅ Công thức có sẵn<br>⚠️ **Modular** — không nhìn thấy dư thừa giữa các fact (§6.3)<br>⚠️ Mâu thuẫn với information gain (§6.1) |
| **Information gain** | `IG(f) = I(Y ; f)`. Với phép kiểm tra tất định: `I(Y;f) = H(Q(σ_C(f)))`, `Q(σ) = Σ_{e∈σ} q(e)` | ✅ Đúng lý thuyết<br>⚠️ Cực đại tại `Q = ½`, **không** tại `\|σ\| = 1` như IDF |
| **Feature selection** | Fact = đặc trưng nhị phân. Nhưng ở đây chọn **theo từng instance**, không phải một lần cho toàn bộ mô hình | ✅ Thuộc nhánh *filter* (không *wrapper*)<br>⚠️ Là nguồn của phản biện §9.5 |
| **MMR** | Trừ dư thừa đo bằng **tương đồng nội dung** | ❌ **Sai trục** — §7.2. Đưa vào làm baseline |
| **Submodular optimization** | Khung đúng | ✅ Nền tảng chính — §5 |
| **Budgeted retrieval** | Ràng buộc knapsack trên truy hồi | ✅ |
| **Minimum Test Cover** | Dạng đối ngẫu: chi phí tối thiểu để tách **mọi** cặp | ✅ Cho chỉ số đánh giá rất đẹp — §8.3 |
| **EC² / Equivalence Class Determination** | Golovin, Krause & Ray (2010): chọn phép kiểm tra để phân biệt giả thuyết; hàm mục tiêu cắt cạnh; **submodular** | ⭐ **Phả hệ trực tiếp nhất** — §6.2 |
| **Cây quyết định (CART / ID3)** | Tiêu chí chia nhánh Gini và Information Gain | ⭐ Hàm mục tiêu của bạn là **mở rộng tập-hàm của Gini** — §6.2 |

---

# PHẦN 4 — CÁC PHƯƠNG ÁN HÌNH THỨC HÓA

## F1 — Thiết kế thực nghiệm Bayes *(lý tưởng)*

```
max_S   I(Y ; S | x)          s.t.   c(S) ≤ B
```

| | |
|---|---|
| ✅ | Đúng về lý thuyết thông tin: *tri thức có giá trị khi và chỉ khi nó giảm bất định về nhãn* |
| ✅ | Với `k = 8`, tính hậu nghiệm **chính xác** là chuyện vặt (chỉ 8 giả thuyết) |
| ❌ | Cần mô hình xác suất `P(f \| Y = e)` — phải giả định, và giả định đó khó biện minh |
| ❌ | 🔴 **`I(Y;S)` KHÔNG submodular nói chung** |

> ### ⚠️ Cạm bẫy phải tránh
>
> `I(Y;S)` chỉ submodular khi các quan sát **độc lập có điều kiện cho trước `Y`** (giả thiết kiểu Naive Bayes).
>
> Nếu bạn dùng F1 và tuyên bố "submodular" mà không nêu giả thiết này, phản biện am hiểu sẽ bắt lỗi ngay.

## F2 — Cắt cạnh theo cặp ⭐ *(KHUYẾN NGHỊ)*

```
U(S)  =  Σ_{ {i,j} ⊆ C }  w_ij · φ( n_ij(S) )

    n_ij(S) = | { f ∈ S : sep(f,i,j) = 1 } |
    φ : Z≥0 → R,   lõm, không giảm, φ(0) = 0
```

Hai lựa chọn cho `φ`:

```
φ(n) = min(1, n)            phủ CỨNG   → weighted maximum coverage
φ(n) = 1 − (1−p)^n          phủ MỀM    → probabilistic coverage
```

Diễn giải của phủ mềm: mỗi fact tách cặp `(i,j)` "thành công" với xác suất `p` một cách độc lập; `φ(n)` là xác suất ít nhất một fact thành công.

## F3 — Dạng phủ đối ngẫu

```
min  c(S)     s.t.   n_ij(S) ≥ 1   ∀ cặp {i,j}
```

Đây là **Minimum Test Cover** — NP-khó, greedy cho xấp xỉ `O(log)`.

Không dùng làm thuật toán chính, nhưng cho **một chỉ số đánh giá rất có giá trị**: *ngân sách tối thiểu đủ để phân biệt* (§8.3).

## F4 — Điểm số trừ dư thừa *(họ MMR)*

```
max_S   λ Σ_{f∈S} s(f)  −  (1−λ) Σ_{f,g∈S} sim(f,g)
```

| | |
|---|---|
| ❌ | Không đơn điệu (số hạng bậc hai âm) |
| ❌ | Bài toán max-sum diversification, NP-khó |
| ❌ | 🔴 **Đo sai trục** — §7.2 |

⟹ Đưa vào **làm baseline**, không làm phương pháp.

## F5 — Facility location *(lai relevance × separation)*

```
U(S)  =  Σ_{ {i,j} }  w_ij · max_{f ∈ S} [ sep(f,i,j) · rel(f,x) · γ(f) ]
```

✅ Facility location là đơn điệu submodular.
✅ Cho phép relevance **điều biến liên tục** khả năng tách, thay vì nhân rời rạc.

⟹ Biến thể đáng ablate của F2.

---

# PHẦN 5 — ĐỊNH LÝ SUBMODULAR VÀ BẢO ĐẢM THUẬT TOÁN

## 5.1. Định lý và chứng minh

> ### Mệnh đề 1
> Cho `φ : Z≥0 → R` lõm, không giảm, `φ(0) = 0`, và `w_P ≥ 0` với mọi cặp `P`.
> Đặt `D_P = { f ∈ F(C) : sep(f, P) = 1 }` (tập fact tách cặp `P`). Khi đó
> ```
> U(S) = Σ_P  w_P · φ( |S ∩ D_P| )
> ```
> là **đơn điệu không giảm** và **submodular** trên `2^{F(C)}`.

### Chứng minh

**(i) Đơn điệu.** Với `S ⊆ T`: `|S ∩ D_P| ≤ |T ∩ D_P|`. Vì `φ` không giảm nên `φ(|S ∩ D_P|) ≤ φ(|T ∩ D_P|)` với mọi `P`. Tổng có trọng số không âm giữ nguyên bất đẳng thức. ∎

**(ii) Submodular.** Submodularity đóng dưới tổ hợp tuyến tính không âm, nên chỉ cần chứng minh cho một số hạng. Cố định `P`, đặt `g(S) = φ(|S ∩ D_P|)`.

Lấy `S ⊆ T ⊆ F(C)` và `f ∉ T`. Xét hai trường hợp:

**Trường hợp `f ∉ D_P`:**
```
Δg(f | S) = φ(|S ∩ D_P|) − φ(|S ∩ D_P|) = 0 = Δg(f | T)     ✓
```

**Trường hợp `f ∈ D_P`:** đặt `a = |S ∩ D_P|`, `b = |T ∩ D_P|`. Vì `S ⊆ T` nên `a ≤ b`.
```
Δg(f | S) = φ(a+1) − φ(a)
Δg(f | T) = φ(b+1) − φ(b)
```
Do `φ` lõm, dãy sai phân bậc một `φ(m+1) − φ(m)` **không tăng** theo `m`. Với `a ≤ b`:
```
φ(a+1) − φ(a)  ≥  φ(b+1) − φ(b)
⟹  Δg(f | S) ≥ Δg(f | T)     ✓
```

Vậy `g` submodular. Tổng `U = Σ_P w_P g_P` với `w_P ≥ 0` là submodular. ∎

### Hệ quả — cả hai lựa chọn `φ` đều hợp lệ

| `φ(n)` | Lõm? | Không giảm? | `φ(0)=0`? |
|---|---|---|---|
| `min(1, n)` | ✅ | ✅ | ✅ |
| `1 − (1−p)^n`, `p ∈ (0,1)` | ✅ | ✅ | ✅ |

## 5.2. 🔴 Bảo đảm xấp xỉ — phần đã ĐÍNH CHÍNH

| Ràng buộc | Thuật toán | Bảo đảm | Nguồn |
|---|---|---|---|
| **Lực lượng** `\|S\| ≤ m` | greedy chuẩn | **`1 − 1/e ≈ 0,632`** | Nemhauser, Wolsey & Fisher (1978) |
| **Knapsack** `c(S) ≤ B` | greedy tỉ lệ `ΔU/c` **đơn thuần** | ❌ **KHÔNG có bảo đảm hằng số** | — |
| **Knapsack** | **greedy sửa đổi** = `max(` greedy tỉ lệ `,` phần tử đơn tốt nhất `)` | **`½(1 − 1/e) ≈ 0,316`** | Khuller, Moss & Naor (1999) |
| **Knapsack** | liệt kê mọi tập con cỡ ≤ 3 rồi greedy | **`1 − 1/e`** | Sviridenko (2004) |

### Vì sao greedy tỉ lệ đơn thuần thất bại

Phản ví dụ kinh điển: hai fact
```
f₁ :  ΔU = 1+ε,  c = 1        → tỉ lệ ≈ 1+ε     (greedy chọn f₁)
f₂ :  ΔU = B,    c = B        → tỉ lệ = 1
```
Greedy chọn `f₁`, hết chỗ cho `f₂`, thu được `1+ε` thay vì `B`. Tỉ số `(1+ε)/B → 0` khi `B → ∞`. **Tệ tùy ý.**

Greedy **sửa đổi** khắc phục đúng trường hợp này bằng cách so với phần tử đơn tốt nhất.

### Vì sao không dùng Sviridenko

Liệt kê bộ phận mọi tập con cỡ ≤ 3 cần `O(n⁵)` lần đánh giá hàm. Với `n = |F(C)| ≈ 300`:
```
300⁵  ≈  2,4 × 10¹²      ⟹  không chạy nổi
```

## 5.3. ⭐ Khuyến nghị thực tế — và vì sao nó MẠNH hơn

```
┌────────────────────────────────────────────────────────────────┐
│  1. Thuật toán chính                                           │
│     greedy sửa đổi KMN        → ½(1−1/e), chạy mili-giây       │
│                                                                │
│  2. Tham chiếu                                                 │
│     ILP chính xác (OR-Tools/CBC) trên mẫu ~200 câu             │
│                → báo cáo KHOẢNG CÁCH THỰC TẾ                   │
└────────────────────────────────────────────────────────────────┘
```

Với `|F(C)| ≈ 300` biến nhị phân và một ràng buộc knapsack, bài toán phủ cực đại giải chính xác trong vài giây.

> ### 💡 Điều này LÀM MẠNH chương lý thuyết
>
> Bạn không phải nấp sau một cận lỏng (`0,316`).
>
> Bạn báo cáo: **"greedy đạt 97,x% giá trị tối ưu trên mẫu kiểm chứng"** — một con số thật, mạnh hơn nhiều so với một bảo đảm xấu-nhất-trường-hợp.
>
> Đồng thời điều này **vô hiệu hóa trước** phản biện §9.6.

### Mô hình ILP

```
biến      z_f ∈ {0,1}     ∀ f ∈ F(C)          fact f có được chọn không
          y_P^m ∈ {0,1}   ∀ P, m = 1..|D_P|   cặp P được tách bởi ≥ m fact

max       Σ_P w_P Σ_m [ φ(m) − φ(m−1) ] · y_P^m
s.t.      Σ_f c(f) · z_f  ≤  B
          Σ_m y_P^m  ≤  Σ_{f ∈ D_P} z_f       ∀ P
          y_P^m ≤ y_P^{m−1}                    ∀ P, m ≥ 2
```

Tuyến tính hóa `φ` lõm bằng sai phân giảm dần — hợp lệ chính xác vì `φ` lõm.

---

# PHẦN 6 — CHỌN TRỌNG SỐ `w_ij`: MỘT KẾT QUẢ LÝ THUYẾT

## 6.1. Mâu thuẫn giữa IDF và Information Gain

Xét fact `f` với `|σ_C(f)| = σ`. Số cặp nó tách được:

```
#cặp tách  =  σ · (k − σ)          →  CỰC ĐẠI tại σ = k/2
```

Nhưng công thức IDF:

```
disc(f, C) = log(k / σ)            →  CỰC ĐẠI tại σ = 1
```

```
 giá trị
    │        IDF: log(k/σ)
    │     ╲
    │      ╲
    │       ╲___
    │           ╲────────___
    │   ╭───────────╮            #cặp: σ(k−σ)
    │  ╱             ╲
    │ ╱               ╲
    ├──┬────┬────┬────┬────┬──►  σ
    0  1   k/4  k/2  3k/4  k
```

### ⟹ Hai công thức MÂU THUẪN NHAU.

- **Lý thuyết thông tin / cây quyết định:** fact tốt nhất **chia đôi** tập ứng viên
- **IDF:** fact tốt nhất **chỉ đúng với một** ứng viên

## 6.2. ⭐ Lời giải — và đây là kết quả nên đưa vào luận văn

Đặt `w_ij = q(eᵢ) · q(eⱼ)`. Trọng lượng mà **một** fact cắt được:

```
Σ_{i ∈ σ, j ∉ σ} q_i q_j  =  Q(σ) · ( 1 − Q(σ) )       với  Q(σ) = Σ_{e∈σ} q(e)
```

> ### Nhận ra ngay: đây chính là ĐỘ GIẢM TẠP CHẤT GINI — tiêu chí chia nhánh của CART.

```
╔═══════════════════════════════════════════════════════════════════════╗
║   Hàm mục tiêu F2 với  w_ij = q_i · q_j                               ║
║                                                                       ║
║     =  mở rộng TẬP-HÀM của tiêu chí Gini (CART)                       ║
║     =  EC² (Golovin–Krause–Ray 2010) với lớp tương đương đơn tử,      ║
║        dưới ràng buộc ngân sách, ở chế độ KHÔNG THÍCH NGHI            ║
╚═══════════════════════════════════════════════════════════════════════╝
```

⟹ **Hàm mục tiêu của bạn không phải bịa ra.** Nó là mở rộng tự nhiên của một tiêu chí kinh điển sang bối cảnh *nhiều phép kiểm tra, có ngân sách, không thích nghi*.

## 6.3. IDF trở thành trường hợp đặc biệt

| Hình dạng hậu nghiệm `q` | Fact tối ưu | Công thức đúng |
|---|---|---|
| **Nhọn** — retriever tự tin, khối lượng dồn vào `e₁` | fact chỉ đúng với `e₁` → tách `e₁` khỏi `k−1` loại còn lại, toàn cặp trọng số cao | ≈ **IDF** |
| **Phẳng** — retriever lưỡng lự | fact chia đôi **khối lượng xác suất** | **Gini / balanced split** |

> `w_ij = q_i q_j` **tự động nội suy giữa hai chế độ.**
> **IDF là xấp xỉ của nó khi hậu nghiệm nhọn.**

Đây là một đóng góp lý thuyết nhỏ nhưng thật, trình bày gọn trong một trang, và cho phép bạn **giải thích** vì sao công thức `disc` trực giác ban đầu vừa đúng vừa chưa đủ.

## 6.4. Vì sao điểm số từng fact là CHƯA ĐỦ

IDF là hàm **modular** — nó chấm điểm từng fact độc lập. Nó **không nhìn thấy** dư thừa:

```
f₃ : σ_C = {e₁}   disc = log(k)   tách (1,2) và (1,3)
f₅ : σ_C = {e₁}   disc = log(k)   tách (1,2) và (1,3)      ← TRÙNG HOÀN TOÀN

top-k theo điểm số  → chọn cả f₃ và f₅,  ΔU(f₅ | {f₃}) ≈ 0   ❌ lãng phí
greedy submodular   → chọn f₃, rồi bỏ qua f₅               ✅
```

> ### Đây chính là lập luận cho việc cần một HÀM TẬP, không chỉ cần điểm số.
>
> Và nó cho một **dự đoán kiểm chứng được**: ablation A2 (`top-k theo s(f)` vs `greedy`) sẽ chênh lệch **đúng trên những instance có độ dư thừa cao trong không gian nhãn** — và §8.4 đo được độ dư thừa đó.

---

# PHẦN 7 — SO SÁNH BA TRIẾT LÝ CHỌN LỌC

## 7.1. Phát biểu hình thức của sự khác biệt

```
Relevance       :  điểm của f là hàm của  ( f, x )
Diversity/MMR   :  điểm của f là hàm của  ( f, x, S )
Discriminative  :  điểm của f là hàm của  ( f, x, S, C )
                                                    ↑
                                         PHỤ THUỘC TẬP ỨNG VIÊN
                                         = chính là tính mới
```

> ### Mệnh đề 2 (phát biểu tính mới)
> Relevance và MMR **bất biến** dưới phép hoán vị nhãn của `C`.
> Chọn lọc phân biệt **không bất biến**.

Đây là câu phát biểu hình thức, gọn, kiểm chứng được về đóng góp. **Dùng nó trong phần related work.**

## 7.2. Vì sao MMR đo sai trục

MMR trừ dư thừa đo bằng **tương đồng nội dung** `sim(f,g)` trong không gian ngữ nghĩa. Cái cần trừ là dư thừa trong **không gian nhãn**.

| Tình huống | `sim(f,g)` | MMR làm gì | Dư thừa thật? |
|---|---|---|---|
| Hai fact chủ đề khác hẳn nhau, nhưng **cùng đúng với cả `k` ứng viên** | **thấp** | giữ cả hai | ✅ **Dư thừa hoàn toàn** — cả hai tách 0 cặp |
| Hai fact diễn đạt gần giống nhau, nhưng `σ_C` **khác nhau** | **cao** | loại một cái | ❌ **Không dư thừa** — chúng tách các cặp khác nhau |

> ### MMR đa dạng hóa NỘI DUNG. Ta cần đa dạng hóa PHÂN HOẠCH.
> Hai chuyện khác nhau.

## 7.3. ⭐ Phản ví dụ cụ thể — nên đưa nguyên vào luận văn

```
C = { e₁, e₂, e₃ },   q = (0.40, 0.35, 0.25),   ngân sách = 2 fact

 fact   σ_C            rel(f,x)   tách các cặp        #cặp
 ────────────────────────────────────────────────────────────
  f₁   {e₁,e₂,e₃}       0.95      —                    0
  f₂   {e₁,e₂,e₃}       0.90      —                    0
  f₃   {e₁}             0.40      (1,2) (1,3)          2
  f₄   {e₂}             0.35      (1,2) (2,3)          2

 ──────────────────────────────────────────────────────────────
 RELEVANCE      → { f₁, f₂ }    phủ 0/3 cặp    ❌ không quyết định được gì
 MMR            → { f₁, f₃ }    phủ 2/3 cặp    ⚠️ tình cờ đúng một phần
                  (f₂ bị loại vì sim(f₁,f₂) cao)
 DISCRIMINATIVE → { f₃, f₄ }    phủ 3/3 cặp    ✅ xác định được nhãn
 ──────────────────────────────────────────────────────────────
```

Ba triết lý cho ba tập **khác nhau**. Chỉ một trong ba giải quyết được bài toán.

> Phản ví dụ này thuyết phục hơn nhiều so với một đoạn văn giải thích. **Đặt nó ngay đầu chương lý thuyết.**

---

# PHẦN 8 — CHỈ SỐ ĐÁNH GIÁ NĂNG LỰC PHÂN BIỆT

> ## 🛡️ Ý nghĩa chiến lược
>
> Các chỉ số dưới đây **KHÔNG dùng tới mô hình hạ nguồn**.
>
> Chúng vì thế **miễn nhiễm với phản biện R1**: *"cải thiện là do mô hình lớn hay do phương pháp?"*
>
> Đây là lý do quan trọng nhất để có một chương lý thuyết riêng.

## 8.1. Tỉ lệ tách cặp có trọng số (PSR)

```
PSR(S) = U(S) / U(F(C))     ∈ [0, 1]
```

Nội tại, rẻ, tính được cho mọi câu. **Chỉ số chủ lực.**

## 8.2. ⭐ Đường cong phủ phân biệt

```
 PSR
 1.0 ┤                          ╭─────────── phân biệt (đề xuất)
     │                    ╭─────╯
 0.8 ┤              ╭─────╯       ╭────────── chỉ relevance (= RAG)
     │         ╭────╯      ╭──────╯
 0.6 ┤     ╭───╯     ╭─────╯
     │  ╭──╯   ╭─────╯              ╭──────── ngẫu nhiên
 0.4 ┤ ╱  ╭────╯          ╭─────────╯
     │╱╭──╯      ╭────────╯
 0.2 ┤╭╯  ╭──────╯
     ├┴──┬─────┬─────┬─────┬─────┬─────┬───►  ngân sách (token)
     0  100   200   300   400   500   600
```

Đây là **bản nội tại của đường cong ngân sách–F1**, và là hình thứ hai của luận văn. Nó **tách bạch đóng góp của phương pháp khỏi năng lực của mô hình hạ nguồn**.

## 8.3. ⭐ Ngân sách tối thiểu đủ (MSB) — từ F3

```
MSB(x) = min { c(S)  :  n_ij(S) ≥ 1  ∀ cặp {i,j} ⊆ C(x) }
```

Báo cáo **phân bố** trên tập test. Rất dễ diễn giải:

> *"Trung vị cần 180 token tri thức ontology để phân biệt hoàn toàn tập ứng viên.
> Nhưng **12% số câu KHÔNG THỂ phân biệt được ở bất kỳ ngân sách nào** — kho fact không chứa đủ thông tin."*

Con số 12% đó chính là **TRẦN LÝ THUYẾT do ontology áp đặt**.

Đây là một kết quả rất mạnh, và **nối thẳng với số liệu diff coverage của Cổng 1** (10,9% cặp có diff rỗng, 63,8% có diff ≤ 2).

## 8.4. Tỉ lệ dư thừa

```
Redundancy(S) = | { f ∈ S : ΔU(f | S \ {f}) = 0 } | / |S|
```

Đo trực tiếp mức lãng phí của chiến lược top-k theo điểm số.

⟹ **Đây là thí nghiệm chứng minh §6.4** — vì sao cần hàm tập, không chỉ cần điểm số từng fact.

## 8.5. Các chỉ số bổ trợ

| Chỉ số | Công thức | Vai trò |
|---|---|---|
| Khoảng cách tối ưu của greedy | `U(S_greedy) / U(S_ILP)` | Trả lời §5.2 bằng số thật |
| Tỉ lệ giải quyết cặp khó | PSR giới hạn trên danh sách cặp dễ nhầm | Nối với confusable-pair accuracy |
| AUC đường cong phủ | tích phân của §8.2 | Một con số tóm tắt |
| Entropy hậu nghiệm còn lại | `H(Y \| S)` dưới mô hình đọc giả định | Nối với F1 |
| Tương quan `PSR ↔ acc` | Spearman / Kendall | 🔴 **Kiểm chứng tính hợp lệ của surrogate** — §9.1 |

---

# PHẦN 9 — ĐIỂM YẾU LÝ THUYẾT VÀ PHẢN BIỆN

## 9.1. 🔴 Khoảng cách surrogate — phản biện mạnh nhất

> *"Bảo đảm của em nằm trên `U`, không phải trên độ chính xác. Không có định lý nào nối hai thứ."*

### **Đúng hoàn toàn. Đừng chống chế.**

Trả lời đúng:

1. `U` là **mục tiêu thiết kế**, không phải cận hiệu năng — nói thẳng như vậy
2. Tính hợp lệ của surrogate được **kiểm chứng thực nghiệm**: đo tương quan Spearman giữa `PSR(S)` và độ chính xác hạ nguồn (§8.5)
3. Tương quan cao → surrogate hợp lệ. Tương quan thấp → **đó là một phát hiện**, và bạn báo cáo nó

## 9.2. Ngoại diên cứng — và mở rộng bảo toàn submodularity

`σ(f)` đang là tập cứng. Thực tế fact có mức độ. Mở rộng:

```
μ_f(e) ∈ [0,1]                          mức độ fact f đúng với loại e
sep(f,i,j) = | μ_f(eᵢ) − μ_f(eⱼ) |      độ tách liên tục
n_ij(S) := Σ_{f∈S} sep(f,i,j)           (giờ là số thực, không phải số đếm)
```

> ### ✅ Submodularity VẪN GIỮ NGUYÊN
>
> Chứng minh §5.1 chỉ cần `φ` lõm áp lên một **hàm tập modular**. `Σ_{f∈S} sep(f,i,j)` vẫn modular theo `S`. Lập luận sai phân giảm dần chuyển sang trường hợp liên tục không đổi.

Nêu mở rộng này trong luận văn để chứng tỏ khung hình thức đủ tổng quát.

## 9.3. Tính không thích nghi

Ta chọn toàn bộ `S` một lần. Lý thuyết mạnh hơn (adaptive submodularity — Golovin & Krause 2011) yêu cầu **quan sát được kết quả** của từng phép kiểm tra.

Ở đây ta **không hỏi, ta kể** — không có kết quả để quan sát.

⟹ Không thích nghi là **đúng bài toán**, không phải thiếu sót. Nêu rõ điều này để biến một điểm yếu tiềm tàng thành một lựa chọn có lý do.

## 9.4. Mô hình người đọc là ngầm định

> *"Hàm mục tiêu giả định rằng bên tiêu thụ tri thức THỰC SỰ dùng được một fact phân biệt. Không có gì bảo đảm điều đó."*

Đây là phê phán **sâu nhất về mặt khái niệm**.

Trả lời trung thực: đó chính là lý do phải có **cả đánh giá nội tại (§8) lẫn ngoại tại**.

```
chỉ số nội tại   →  đo CƠ HỘI phân biệt          (thuộc về phương pháp)
chỉ số ngoại tại →  đo việc KHAI THÁC cơ hội đó   (thuộc về mô hình hạ nguồn)
```

Tách bạch hai thứ này chính là điểm mạnh của thiết kế, không phải điểm yếu.

## 9.5. 🔴 "Đây chỉ là feature selection khoác áo ontology"

> *"Fact `lex` được khai thác từ dữ liệu huấn luyện. Vậy đây là một bộ chọn đặc trưng Naive Bayes đội lốt ontology."*

### Đây là phản biện NGUY HIỂM NHẤT về mặt định vị, và nó có lý một phần.

**Phòng thủ ba tầng:**

| | Phòng thủ |
|---|---|
| **1** | **Ablation A9 là BẮT BUỘC** — tách bạch fact **suy từ ontology** (`name`, `gloss`, `edge`, `hier`) và fact **suy từ dữ liệu** (`lex`, `exemplar`), báo cáo riêng từng nhánh |
| **2** | Trong **zero-shot**, nhánh dữ liệu **bằng 0** ⟹ mọi cải thiện còn lại đều là của ontology |
| **3** | Trong **xuyên ngữ**, nhánh dữ liệu cũng **bằng 0** ⟹ tương tự |

> ⟹ **Kịch bản zero-shot và xuyên ngữ trở thành nơi lập luận ontology SẠCH NHẤT.**
>
> Đây là thêm một lý do nữa **không nên bỏ chương đa ngôn ngữ**.

## 9.6. "Quy mô quá nhỏ, cần gì tối ưu submodular"

> *"Em có 8 ứng viên và 40 fact. Cứ liệt kê hết là xong."*

**Trả lời trung thực:** đúng, ILP giải được ở quy mô này (§5.3 đã chủ động nêu điều đó).

Giá trị của hình thức hóa **không phải** làm cho một bài toán bất khả thi trở nên khả thi. Giá trị của nó là **GỌI TÊN ĐÚNG HÀM MỤC TIÊU**.

Không có §1.1 và §6.2, người ta sẽ mặc định dùng relevance — và §7.3 cho thấy relevance **phủ 0/3 cặp**.

> ### Hình thức hóa ở đây là đóng góp mang tính ĐẶC TẢ (characterization), không phải đóng góp mang tính THUẬT TOÁN.
>
> **Nói thẳng như vậy thì không ai bắt bẻ được.**

## 9.7. Các phản biện nhỏ hơn

| # | Phản biện | Trả lời |
|---|---|---|
| a | `w_ij` lấy từ tầng truy hồi → lan truyền lỗi | A3 đã ablate: đều / `q_i q_j` / tiên nghiệm nhầm lẫn / **oracle** |
| b | `1−(1−p)^n` ngầm giả định các sự kiện tách **độc lập** | Đúng. Nhưng `φ` **lõm bất kỳ** đều dùng được — A4 khảo sát độ nhạy |
| c | Chi phí = số token, bỏ qua tương tác/nén giữa fact | Hạn chế đã biết; nêu trong limitations |
| d | Fact suy biến `σ_C = C` bị loại, nhưng có thể vẫn cần cho lớp `None` | Chính là lý do có `B_shared` — A8 ablate tỉ lệ `ρ` |
| e | `C(x)` có thể không chứa nhãn đúng | `recall@k` đã đo; thí nghiệm oracle-candidate cho cận trên |

---

# PHẦN 10 — THIẾT KẾ ABLATION *(chỉ trong phạm vi bài toán chọn lọc)*

| # | Trục | Các mức | Kiểm chứng điều gì |
|---|---|---|---|
| **A1** | **Hàm mục tiêu** | random · rel-only · disc-only · rel×disc (modular) · **F2 phủ cặp** · F5 facility · F4 MMR | 🔴 Trục chính. `rel-only` = **RAG** |
| **A2** | **Thuật toán** | top-k theo `s(f)` · greedy tỉ lệ · **KMN sửa đổi** · **ILP chính xác** | Hàm tập có hơn điểm số không (§6.4)? Greedy cách tối ưu bao xa (§5.3)? |
| **A3** | **Trọng số `w_ij`** | đều · **`q_i·q_j`** · ma trận nhầm lẫn tiên nghiệm · **oracle** | ⭐ Kiểm chứng §6. Oracle cho cận trên |
| **A4** | **Hàm `φ`** | `min(1,n)` cứng · `1−(1−p)^n` với `p ∈ {0.3, 0.5, 0.7, 0.9}` | Độ nhạy tham số bão hòa |
| **A5** | **Mô hình chi phí** | đồng nhất (đếm fact) · số token thật | Ràng buộc knapsack có thực sự cần không? |
| **A6** | **Độ tin cậy `γ`** | có · không | Kết quả kiểm toán G5 có đáng đưa vào không? |
| **A7** | **Kích thước `k`** | 3 · 5 · 8 · 12 · 20 | ⭐ `disc` phụ thuộc `C` → tương tác L1 ↔ L3 |
| **A8** | **Phân hoạch ngân sách `ρ`** | 0 · 0.1 · 0.2 · 0.4 | Khối ngữ cảnh chung có đáng không? |
| **A9** | 🔴 **Nguồn fact** | **chỉ ontology** · **chỉ dữ liệu** · cả hai | 🔴 **BẮT BUỘC** — phòng thủ §9.5 |
| **A10** | **Độ mịn của fact** | CoSuper gom · CoSuper bung | Đã biết là quan trọng (`Conflict` có 18 subtype) |

---

# PHẦN 11 — KHUYẾN NGHỊ CHO LUẬN VĂN

## 11.1. Công thức chốt

```
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║   max_S    Σ_{i<j}  q(eᵢ)·q(eⱼ) · ( 1 − (1−p)^{ n_ij(S) } )      ║
║                                                                   ║
║   s.t.     Σ_{f∈S} c(f)  ≤  B                                     ║
║                                                                   ║
╠═══════════════════════════════════════════════════════════════════╣
║   thuật toán chính : greedy sửa đổi KMN      → ½(1 − 1/e)         ║
║   tham chiếu       : ILP trên mẫu ~200 câu   → khoảng cách thực   ║
╚═══════════════════════════════════════════════════════════════════╝
```

## 11.2. Sáu lý do chọn F2

| # | Lý do |
|---|---|
| **1** | **Submodular vô điều kiện** — không cần giả thiết độc lập có điều kiện như F1 |
| **2** | Chứng minh gọn, **~15 dòng** — vừa tầm một chương luận văn ThS |
| **3** | **Phả hệ mạnh**: Gini (CART) → EC² (Golovin–Krause–Ray) → Budgeted Max Coverage (KMN). Related work viết dễ, và hàm mục tiêu **không bị coi là tùy tiện** |
| **4** | **Giải được chính xác** ở quy mô này → không phải nấp sau cận lỏng |
| **5** | **IDF là trường hợp đặc biệt** → giải thích được vì sao chỉ dùng điểm số từng fact là chưa đủ (§6.3, §6.4) |
| **6** | Các chỉ số nội tại (§8) **rơi ra trực tiếp** từ hàm mục tiêu → có đánh giá **không phụ thuộc mô hình hạ nguồn** |

## 11.3. Cấu trúc chương lý thuyết đề xuất

```
3.1  Động cơ            →  phản ví dụ §7.3 (đặt NGAY ĐẦU chương)
3.2  Hình thức hóa      →  fact = phép kiểm tra §1.1, các định nghĩa §2
3.3  Mục tiêu lý tưởng  →  F1, và vì sao nó khó (§4-F1)
3.4  Surrogate          →  F2, Mệnh đề 1 + chứng minh (§5.1)
3.5  Thuật toán         →  §5.2 bảo đảm, §5.3 ILP tham chiếu
3.6  Chọn trọng số      →  §6: Gini/EC², IDF là trường hợp đặc biệt
3.7  So sánh            →  §7: Mệnh đề 2, ba triết lý
3.8  Chỉ số nội tại     →  §8
3.9  Hạn chế            →  §9.1–9.4 (chủ động nêu, đừng chờ bị hỏi)
```

> Cấu trúc *lý tưởng → khó → surrogate có bảo đảm → kiểm chứng khoảng cách thực nghiệm* là một mạch lập luận rất chuẩn mực. Hội đồng sẽ nhận ra ngay.

## 11.4. Nêu F1 như "mục tiêu lý tưởng"

Trình bày F1 trong phần cơ sở, rồi nói rõ: **F2 là surrogate submodular vô điều kiện của F1**, và với một phép kiểm tra đơn lẻ, `w = q_i q_j` cho Gini còn `φ` = entropy nhị phân cho information gain — hai tiêu chí kinh điển gặp nhau tại đây.

---

# PHẦN 12 — VIỆC TIẾP THEO

| | Việc | Phụ thuộc |
|---|---|---|
| ✅ | Cổng 1 phần A — cấu trúc đồ thị + diff coverage | xong |
| 🔴 | **Script đo chỉ số nội tại** — PSR, MSB, đường cong phủ, khoảng cách greedy–ILP | **Chạy được NGAY trên ontology hiện có, không cần LLM, không cần dataset** |
| ⬜ | Cổng 1 phần B — diff coverage trên lexicalization | cần OntoEvent |
| ⬜ | Viết 100 gloss (L0b) | không phụ thuộc gì |
| ⬜ | Cài KMN + ILP, chạy A2 | sau script trên |

> 💡 **Ưu tiên:** script §8 **không cần LLM và không cần dataset** — nó chạy trên đúng ontology đã dựng ở Cổng 1. Nghĩa là bạn có thể có **kết quả thực nghiệm cho cả chương lý thuyết** trước khi tải bất kỳ dữ liệu nào.

---

## Tài liệu tham khảo cần trích dẫn

1. Nemhauser, Wolsey & Fisher (1978). *An analysis of approximations for maximizing submodular set functions — I*. Mathematical Programming.
2. Khuller, Moss & Naor (1999). *The budgeted maximum coverage problem*. Information Processing Letters.
3. Sviridenko (2004). *A note on maximizing a submodular set function subject to a knapsack constraint*. Operations Research Letters.
4. Golovin, Krause & Ray (2010). *Near-Optimal Bayesian Active Learning with Noisy Observations*. NIPS.
5. Golovin & Krause (2011). *Adaptive Submodularity*. JAIR.
6. Breiman, Friedman, Olshen & Stone (1984). *Classification and Regression Trees*.
7. Carbonell & Goldstein (1998). *The use of MMR, diversity-based reranking…*. SIGIR.
8. Krause & Guestrin (2005). *Near-optimal Nonmyopic Value of Information in Graphical Models*. UAI.
