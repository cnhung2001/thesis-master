# Phân tích bài báo OntoED và Xác định Khoảng trống Nghiên cứu

**Học viên:** Cao Nguyễn Hùng — MSHV 24025006
**GVHD:** PGS.TS. Trần Trọng Hiếu
**Ngày lập:** 21/09/2026

**Tài liệu nguồn:**
- Deng et al. (2021), *OntoED: Low-resource Event Detection with Ontology Embedding*, ACL 2021 (arXiv:2105.10922v4)
- Đề cương Luận văn Thạc sĩ (bản Final, 15/10/2025)

**Định hướng luận văn:** Phát hiện sự kiện ít tài nguyên · Ontology sự kiện làm tri thức ngoài · Suy luận trên đồ thị ontology · Sinh prompt tự động · Phát hiện sự kiện dựa trên LLM · Giai đoạn hiện tại: chỉ tiếng Anh.

---

## ⚠️ Lưu ý quan trọng trước khi đọc

Tên đề tài đã đăng ký trong đề cương là **"…cho bài toán Phát hiện sự kiện Đa ngôn ngữ trong điều kiện ít tài nguyên"**, và kế hoạch thực hiện (mục 3, giai đoạn 01/2026–03/2026) cam kết xây dựng bộ kiểm thử **tiếng Việt**. Trong khi đó định hướng hiện tại là **chỉ tiếng Anh**.

Tài liệu này được viết theo phạm vi tiếng Anh như yêu cầu, và có đánh dấu những chỗ mà một hướng nghiên cứu cần "sống sót" được khi mở rộng đa ngôn ngữ về sau. Tuy nhiên cần **sớm quyết định một trong hai**:

1. Giữ nguyên chương đa ngôn ngữ (tiếng Việt) như đã đăng ký, hoặc
2. Xin ý kiến GVHD về việc điều chỉnh tên đề tài / phạm vi.

Đây là vấn đề thủ tục nhưng ảnh hưởng trực tiếp đến hội đồng bảo vệ.

---

# PHẦN 1 — PHÂN TÍCH BÀI BÁO ONTOED

## 1.1. Bài toán nghiên cứu

Bài báo giải quyết hai dạng "ít tài nguyên" (low-resource) khác nhau về bản chất mà các công trình trước thường gộp làm một:

### (a) Phân bố nhãn đuôi dài (long-tail)

Trong FewEvent/MAVEN, tần suất các loại sự kiện chênh nhau tới ba bậc độ lớn: `Attack` = 4.816 mẫu so với `Riot` = 30 mẫu. Trong chính bộ OntoEvent do nhóm tác giả xây dựng: `Catastrophe` = 3.974 mẫu so với `Pardon` = 10 mẫu. Các mô hình ED có giám sát vì thế quá khớp (overfit) vào phần đầu phân bố.

### (b) Tập loại sự kiện mở và liên tục biến đổi

Ứng dụng thực tế liên tục sinh ra loại sự kiện mới. ED truyền thống không tái sử dụng được annotation của các loại đã có, vì tầng softmax coi mỗi loại sự kiện là một nhãn **nguyên tử, độc lập, hoán vị được với nhau**.

### Chẩn đoán cốt lõi của bài báo

Giả định one-hot **vứt bỏ hoàn toàn thông tin rằng các loại sự kiện có quan hệ ngữ nghĩa với nhau**. Nếu biết `Attack —CAUSE→ Sentence` và `Sentence —BEFORE→ Acquit`, thì bằng chứng về `Attack` cũng là bằng chứng (một phần) về `Acquit`.

Công trình ontology trước đó (Huang et al. 2018, ZSEE) chỉ dùng **cấu trúc nội tại** (intra-structure: trigger, tham thể, cấu trúc AMR của một event mention). OntoED bổ sung **cấu trúc liên loại** (inter-structure: cạnh nối giữa các loại sự kiện).

---

## 1.2. Phương pháp cốt lõi

**Tái định nghĩa bài toán: ED = quá trình "dân số hóa" ontology sự kiện (event ontology population).** Cho ontology `O` với tập loại `E` và ngữ liệu `T`, nhiệm vụ là thiết lập liên kết instance → type.

Ba mô-đun, huấn luyện đồng thời (joint training).

### Mô-đun 1 — Phát hiện sự kiện / Dân số hóa Ontology (§3.3)

| Thành phần | Cơ chế |
|---|---|
| Instance encoder | BERT. `X_i^t` = biểu diễn ngữ cảnh của trigger ứng viên; `X_i` = token `[CLS]` cho cả câu. Tác giả tuyên bố mô-đun này có thể thay thế (pluggable). |
| Class encoder | Prototype (Snell et al. 2017): `P_k = (1/N_k) · Σ X_i` — **trung bình cộng thuần túy** của các instance embedding. |
| Event detector | `P(y = e_k) = softmax(−‖X_i^t − P_k‖)`, khoảng cách **Euclid**. Hàm mất mát cross-entropy `L_ED`. |
| Instance relation extractor | Với cặp `(X_i, X_j)`: đặc trưng `[X_i, X_j, X_i ⊙ X_j, X_i − X_j]` → softmax trên 8 nhãn quan hệ. Mất mát `L_RE`. |

`L_OP = γ · L_ED + (1 − γ) · L_RE`

**Tập quan hệ** `R = R_H ⊔ R_T ⊔ R_C`:
- `R_H` (phân cấp) = {SubSuper, SuperSub, CoSuper}
- `R_T` (thời gian) = {Before, After, Equal}
- `R_C` (nhân quả) = {Cause, CausedBy}

### Mô-đun 2 — Học Ontology (§3.4)

**Hoàn thiện ontology:**
- Bộ ba instance → class: `(S_i, triggerIs, x_i^t)` và `(S_i, instanceOf, e_i)`
- Bộ ba class → class: **nâng cấp (lift)** quan hệ mức instance lên mức loại — từ `(X_i, r, X_j)` suy ra `(e_i, r, e_j)`. Cộng thêm SubSuper/SuperSub và CoSuper lấy từ cây phân cấp định nghĩa sẵn.

**Nhúng ontology** theo *giả thiết ánh xạ tuyến tính* (linear map assumption — IterE, Zhang et al. 2019): mỗi quan hệ `r` được biểu diễn bằng **ma trận** `M_r ∈ R^{d×d}`.

```
P*_t = Σ_{(e_h, r, e_t) ∈ O_ℓ}  P_h · M_r          (Eq. 6 — CHỈ láng giềng 1-hop)

P_t  ← λ · P_t + (1 − λ) · P*_t                     (Eq. 7)

φ(e_h, r, e_t) = σ(P_h^⊤ · M_r · P_t)               → mất mát BCE  L_OL
```

### Mô-đun 3 — Suy luận Tương quan Sự kiện (§3.5)

Ba họ tiên đề object property của OWL2, được chuyển thành **ràng buộc ma trận mềm**:

| Tiên đề | Dạng luật | Ràng buộc ma trận |
|---|---|---|
| `subOP(r1, r2)` | `(e_i, r2, e_j) ← (e_i, r1, e_j)` | `M_{r1} = M_{r2}` |
| `inverseOP(r1, r2)` | `(e_i, r1, e_j) ← (e_j, r2, e_i)` | `M_{r1} · M_{r2} = I` |
| `transitiveOP(r)` | `(e_i, r, e_k) ← (e_i, r, e_j), (e_j, r, e_k)` | `M_r · M_r = M_r` |

**Các grounding cụ thể:**
- `subOP`: (Cause, Before)
- `inverseOP`: (SubSuper, SuperSub), (Before, After), (Cause, CausedBy)
- `transitiveOP`: SubSuper, SuperSub, CoSuper, Before, After, Equal

**Giá trị chân lý:**

```
F'_p = ‖M_r^† − M_r^‡‖_F
F_p  = (F_p^max − F'_p) / (F_p^max − F_p^min)  ∈ [0,1]
```

Tức là: **khoảng cách Frobenius giữa hai vế của đẳng thức ma trận**, chuẩn hóa min-max.

```
L_ER = −ψ_S Σ log F_p^S − ψ_V Σ log F_p^V − ψ_T Σ log F_p^T
```

### Hàm mất mát tổng

```
L = α · L_OP + β · L_OL + L_ER
```

với α = 1.5, β = 1, γ = λ = 0.5, ψ_S = ψ_V = 0.5, ψ_T = 1.

---

## 1.3. Đóng góp (theo tuyên bố của tác giả)

1. **Công trình đầu tiên** mô hình hóa tường minh tương quan **liên loại** (inter-type) bằng ontology sự kiện cho ED ít tài nguyên.
2. Khung ED cho phép **liên thông luật ký hiệu với mạng nơ-ron** thông qua ràng buộc trên ma trận quan hệ.
3. **Bộ dữ liệu OntoEvent**: 4.115 văn bản / 60.546 instance / 13 supertype / 100 subtype / 3.804 quan hệ sự kiện–sự kiện. Là bộ dữ liệu ED đầu tiên có annotation quan hệ E-E.

---

## 1.4. Thiết lập thực nghiệm

### Dữ liệu

**Chỉ dùng OntoEvent.** Xây từ MAVEN + FewEvent (bản thân chúng lại xuất phát từ Wikipedia, ACE-2005, TAC-KBP-2017). Quan hệ E-E được **sinh tự động**: TCR (Ning et al. 2018) cho thời gian/nhân quả, JCL (Wang et al. 2020a) cho phân cấp.

| Bộ dữ liệu | #Doc | #Ins | #SuperT | #SubT | #E-E Rel |
|---|---|---|---|---|---|
| ACE 2005 | 599 | 4.090 | 8 | 33 | None |
| TAC KBP 2017 | 167 | 4.839 | 8 | 18 | None |
| FewEvent | – | 70.852 | 19 | 100 | None |
| MAVEN | 4.480 | 111.611 | 21 | 168 | None |
| **OntoEvent** | **4.115** | **60.546** | **13** | **100** | **3.804** |

### Ba kịch bản đánh giá

**(1) Overall Evaluation** — chia instance 0.8/0.1/0.1, **không có** loại mới trong test. Chỉ số: macro P/R, micro F1.
Baselines: DMCNN, JRNN, JMEE, AD-DMBERT, OneIE, PathLM.

| Mô hình | Trigger Ident. F1 | Event Class. F1 |
|---|---|---|
| DMCNN | 64.15 | 63.72 |
| AD-DMBERT | 73.33 | 71.89 |
| OneIE | 73.68 | 71.77 |
| PathLM | 74.91 | 72.83 |
| **OntoED** | **77.29** | **74.92** |

**(2) Few-shot Evaluation** — chia **theo loại sự kiện** 80/10/10, loại trong test **chưa từng thấy** khi train. Huấn luyện với 1/5/10/15/20% dữ liệu.

| Mô hình | 1% | 5% | 10% | 20% |
|---|---|---|---|---|
| ProtoNet | 8.18 | 15.25 | 21.74 | 32.21 |
| DMBPN | 11.25 | 20.03 | 27.69 | 38.06 |
| EKD | 35.82 | 44.51 | 49.64 | 55.95 |
| RCEE | 42.58 | 50.06 | 56.51 | 63.98 |
| **OntoED** | **44.98** | **52.19** | **58.53** | **65.51** |

Hình 4: OntoED chỉ cần **20%** dữ liệu để đạt mức mà DMBPN/EKD cần **60%**.

**(3) Zero-shot Evaluation** — cùng cách chia theo loại; **cấm hoàn toàn** dữ liệu instance khi train ("train models only with event types").

| Mô hình | P | R | F |
|---|---|---|---|
| EKD | 32.58 | 31.77 | 32.17 |
| QAEE | 36.69 | 37.33 | 37.01 |
| RCEE | 37.45 | 36.83 | 37.14 |
| ZSEE | 40.92 | **44.18** | 43.02 |
| **OntoED** | **42.13** | 44.04 | **43.06** |

### Siêu tham số huấn luyện

SGD; 30.000 vòng lặp huấn luyện, 2.000 vòng test; chiều token embedding = **50**; độ dài tối đa 128 token; dropout 0.2; learning rate 1×10⁻³.

### Ablation (Hình 5)

Loại bỏ mô-đun **Correlation Inference** gây suy giảm nặng hơn loại bỏ **Ontology Learning**. Mức sụt giảm F1 được báo cáo: khoảng 6.6–10.9% (overall), 8.1–15.9% (few-shot), 13.9–28.1% (zero-shot).

> **Lưu ý:** phần chữ trong bài và nhãn của Hình 5 gán số liệu **không nhất quán** với nhau. Chỉ nên tin *chiều hướng* (correlation inference quan trọng hơn, và tầm quan trọng tăng dần khi đi từ overall → few-shot → zero-shot), không nên trích dẫn con số cụ thể.

---

## 1.5. Hạn chế do chính tác giả nêu (§5.2 và §6)

**Ba loại lỗi điển hình:**

1. **Cấu trúc láng giềng ontology giống hệt nhau.** `Robbery` và `Kidnapping` cùng supertype `Crime`, và cả hai đều có bộ ba láng giềng `(∗, CAUSE, Arrest)` → mô hình không phân biệt được.
2. **Lỗi trích xuất quan hệ mức instance lan truyền** lên tương quan mức loại.
3. **Một mention ứng với nhiều loại sự kiện.** Câu "Of the 126 people aboard, 47 died and 74 sustained serious injuries" gợi cả `Die` lẫn `Injure`; công thức đơn nhãn bị vỡ.

**Hướng phát triển tác giả đề xuất:** làm giàu ontology và bổ sung nhiều tương quan hơn; khảo sát chiều ngược lại (ED có giúp nhận diện tương quan sự kiện không); phát triển thêm các phương pháp neuro-symbolic.

---

# PHẦN 2 — HẠN CHẾ NGẦM ẨN (phần quan trọng nhất cho luận văn)

Đây là những hạn chế **không** được nêu trong bài báo. Nhiều điểm có thể khai thác trực tiếp.

---

## L1. Đồ thị ontology mức loại phần lớn là **vô thông tin** — và điều này đo đếm được

Tôi đã đếm lại từ phụ lục schema (Bảng 7, 8, 9 của bài báo):

| Loại cạnh | Số lượng (mức loại) |
|---|---|
| **CoSuper** (Σ C(n,2) trên 13 supertype) | **467** vô hướng / 934 có hướng |
| SubSuper + SuperSub | 100 + 100 |
| **Before / After / Equal / Cause / CausedBy** (Bảng 9) | **~54** cặp có hướng |

*(Chi tiết: Business 5, Cause-Effect 7, Commerce 5, Conflict 18, Contact 6, Crime 3, Justice 16, Life 11, Movement 8, Natural-Disaster 3, Personnel 6, Process 4, Transaction 8 = 100 subtype → Σ C(n,2) = 467 cặp CoSuper.)*

### Nghĩa là: cạnh thời gian + nhân quả — **đóng góp được quảng bá là chính** của bài báo — chỉ chiếm khoảng **4–5%** tổng số cạnh mức loại. 95% còn lại là taxonomy và quan hệ anh-em.

**Ba hệ quả:**

**(a)** Phần cải thiện hiệu năng báo cáo được **có thể chủ yếu đến từ cây phân cấp**, chứ không phải từ suy luận nhân quả/thời gian. Ablation trong bài **không tách hai nguồn này**. → *Đây là một ablation còn bỏ ngỏ mà bạn có thể chạy và công bố.*

**(b)** Lỗi loại #1 (Robbery vs Kidnapping) **không phải tai nạn — nó được đảm bảo về mặt cấu trúc**. Gần như mọi láng giềng của một loại đều là anh-em CoSuper, nên phần lớn các loại có vùng láng giềng gần như trùng nhau *theo thiết kế*.

**(c) ⚠️ CẢNH BÁO THỰC TIỄN CHO LUẬN VĂN:** nếu bạn định làm "duyệt đồ thị (graph traversal) trên ontology sự kiện", thì **gần như không có gì để duyệt** ngoài taxonomy. Bậc ra trung bình trên cạnh nhân quả/thời gian ≈ 0.5. Nhiều khả năng bạn sẽ cần **một bước làm giàu ontology trước** thì traversal mới có ý nghĩa. Phải tính công sức cho việc này vào kế hoạch.

---

## L2. Các tiên đề bắc cầu **không hợp lý về mặt ngữ nghĩa** trên chính ontology này

Bài báo khai báo `transitiveOP(Equal)`. Bảng 9 liệt kê:

```
Conflict.Protest EQUAL { Quarreling, Use-Firearm, Violence, Attack,
                         Killing, Besieging, Conquering, Defending }
```

Dưới bao đóng bắc cầu, điều này **ép ra** `Killing EQUAL Quarreling`, và **gộp 8 subtype của Conflict thành một lớp tương đương duy nhất**. Tương tự, `transitiveOP(Before)` trên một đồ thị **không kiểm tra tính phi chu trình** có thể sinh ra `e —BEFORE→ e`.

Không có phát hiện chu trình, không có kiểm tra nhất quán, và **không hề chạy một reasoner OWL nào**. Việc dẫn chiếu OWL2 chỉ mang tính danh nghĩa: các tiên đề chỉ đóng vai trò chính quy hóa mềm (soft regulariser) lên `M_r`, nên **sự bất nhất quán không bao giờ lộ ra thành lỗi — nó chỉ âm thầm bơm nhiễu vào prototype**.

→ Đây là một lỗi cụ thể, có thể chứng minh được. Kiểm toán nó là một phát hiện rẻ tiền và vững chắc cho luận văn.

---

## L3. Phép "nâng cấp" instance → type nhầm lẫn lượng từ tồn tại với lượng từ phổ quát

`(X_i, CAUSE, X_j) ⟹ (e_i, CAUSE, e_j)`.

**Một** cặp instance là đủ để sinh ra một tiên đề mức loại. Bài báo không mô tả bất kỳ ngưỡng support, ngưỡng confidence, hay quy tắc tổng hợp nào. Một false positive duy nhất của TCR sẽ tạo ra một cạnh mức loại **vĩnh viễn**, sau đó lan vào **mọi** prototype qua Eq. 6.

---

## L4. Eq. 6 **không chuẩn hóa** và **không có attention**

`P*_t = Σ_h P_h · M_r` — tổng **không chuẩn hóa** trên các láng giềng. Hai vấn đề:

**(a) Thiên lệch theo bậc đỉnh (degree bias).** Một loại có 20 anh-em CoSuper sẽ có `P*_t` với chuẩn (norm) lớn hơn hẳn loại chỉ có 2 anh-em. Vì phân lớp dùng `softmax(−‖X^t − P_k‖)` — khoảng cách **Euclid**, không phải cosine — nên **chuẩn của prototype bóp méo trực tiếp biên quyết định**. Các loại bậc cao (subtype của Conflict, Justice) bị lợi/thiệt một cách hệ thống.

**(b) Không có trọng số theo độ liên quan.** Mọi láng giềng đóng góp như nhau, bất kể có liên quan đến câu đầu vào hiện tại hay không.

---

## L5. Việc bơm tri thức **mù ngữ cảnh** (context-blind) ⭐

**Đây là khoảng trống quan trọng nhất đối với định hướng của bạn.**

Tri thức được gấp vào `P_k` là **giống hệt nhau cho mọi câu đầu vào**. Nhưng mảnh tri thức nào có tính phân biệt lại **phụ thuộc vào đầu vào**: để phân biệt `Robbery` với `Kidnapping` cần chú ý xem *có người bị giam giữ hay không*, chứ không phải chuyện cả hai đều gây ra `Arrest`.

OntoED **không có cơ chế nào** điều kiện hóa việc dùng tri thức theo instance. Lỗi #1 chính là triệu chứng trực tiếp.

---

## L6. Prototype zero-shot nằm trong **không gian sinh** bởi các prototype đã thấy

Với một loại chưa từng thấy, `P_t` được tạo hoàn toàn bởi Eq. 6 dưới dạng `Σ P_h M_r` — tức là **một tổ hợp tuyến tính của các prototype đã thấy** qua các ánh xạ tuyến tính đã học. Nó **không thể biểu diễn bất kỳ hướng nào trực giao** với span của tập prototype đã thấy.

Điều này giới hạn năng lực biểu đạt zero-shot, và **nhất quán với số liệu**: OntoED **thua** ZSEE về recall (44.04 vs 44.18) trong khi thắng về precision.

**Thêm nữa:** thiết lập "zero-shot" cấm dữ liệu instance nhưng **vẫn giữ quan hệ của loại chưa thấy** — mà những quan hệ đó lại được suy ra *từ chính instance* trong quá trình xây dựng OntoEvent. Đây là một đường **rò rỉ thông tin (leakage)** mà bài báo không đề cập.

---

## L7. Hoàn toàn không dùng ngữ nghĩa của nhãn

Tên loại sự kiện ("Declare-Bankruptcy", "Cause-Change-Of-Position-On-A-Scale") mang tín hiệu từ vựng rất mạnh. OntoED biểu diễn loại **thuần túy bằng trung bình instance**, vứt bỏ cả tên lẫn định nghĩa.

Trong kỷ nguyên LLM đây là hiệu năng cho không mà bài báo bỏ lại — và chính là bề mặt mà bộ sinh prompt của bạn sẽ khai thác.

---

## L8. "Neuro-symbolic" nhưng vẫn là hộp đen

Thành phần ký hiệu **chỉ chính quy hóa `M_r` trong lúc huấn luyện**. Tại thời điểm suy luận: **không có dẫn xuất, không có vết, không có giải thích**. Tuyên bố về suy luận ký hiệu của bài báo yếu hơn đáng kể so với âm hưởng của nó.

→ Vì vậy **yêu cầu về khả năng truy vết / XAI trong đề cương của bạn (§1.3) là một điểm khác biệt thực chất**, không phải lời lẽ suông.

---

## L9. Điểm yếu trong đánh giá

| # | Vấn đề |
|---|---|
| 1 | **Một bộ dữ liệu duy nhất, do chính nhóm tác giả tạo ra.** Không có kết quả trên ACE-2005, MAVEN hay FewEvent → **không so sánh được** với phần còn lại của tài liệu ED. Mọi baseline đều là bản cài lại trên OntoEvent. |
| 2 | **Chênh lệch F1 zero-shot so với ZSEE là 0.04 điểm** — nằm sâu trong nhiễu, nhưng được trình bày như một chiến thắng. |
| 3 | **Không có kiểm định ý nghĩa thống kê** ngoài ±std; không khảo sát độ nhạy siêu tham số (α = 1.5 không được giải thích). |
| 4 | **"Chiều token embedding = 50"** đặt cạnh BERT (768) là **mâu thuẫn nội tại** — hoặc là tàn dư của cấu hình không-BERT, hoặc là lỗi báo cáo. Rủi ro tái lập. |
| 5 | **SGD với lr = 1e-3 trong 30k vòng** trên BERT là một chế độ huấn luyện bất thường. |
| 6 | **Quan hệ ontology là silver-standard** (đầu ra của TCR + JCL), **không có ước lượng precision, không có inter-annotator agreement**. Toàn bộ phương pháp đặt trên annotation chưa được kiểm chứng. |
| 7 | **Nhiễm dữ liệu (contamination):** OntoEvent dẫn xuất từ ACE-2005/Wikipedia/MAVEN, đều trước 2021. LLM bạn dùng gần như chắc chắn đã thấy văn bản này. Số liệu "zero-shot" của bạn sẽ bị nhiễm nếu không kiểm soát. |

---

## L10. Bất đối xứng về chi phí mà bạn sẽ thừa hưởng

OntoED = **một** lượt truyền xuôi BERT cho mỗi câu.
Cách tiếp cận chấm điểm bằng LLM trên 100 loại ứng viên = **100 lượt chấm điểm cho mỗi câu**.

Với tập test ~6.000 instance → **600.000 lời gọi LLM**.

Đây **không phải chú thích cuối trang** — nó quyết định thực nghiệm của bạn có chạy nổi hay không. Bạn cần thiết kế **retrieve-then-rerank ngay từ đầu**.

---

# PHẦN 3 — CÁC KHOẢNG TRỐNG NGHIÊN CỨU

Thang đánh giá: **Tính mới** (Thấp / Trung bình / Cao) · **Độ khó** (cài đặt + tính toán) · **Phù hợp luận văn ThS** (★ trên thang 5, với ~9 tháng còn lại).

---

## G1 — Chọn lọc tri thức có tính phân biệt, điều kiện hóa theo ngữ cảnh

**Nội dung:** Cho câu `x` và tập loại ứng viên `C`, chọn đồ thị con `S ⊆ O` **tối đa hóa độ hữu ích phân biệt** dưới ràng buộc ngân sách token `B`, thay vì nhồi toàn bộ vùng láng giềng của một loại.

**Vì sao là khoảng trống:** OntoED tổng hợp đều nhau và mù ngữ cảnh (L4, L5), và chính error analysis của nó cho thấy cái giá phải trả. Trong bối cảnh prompting điều này **tệ hơn**, không phải nhẹ hơn — context hữu hạn, và các bộ ba không liên quan đã được chứng minh là **làm giảm** hiệu năng in-context chứ không chỉ pha loãng nó. Chưa có công trình ED nào phát biểu bài toán chọn lọc tri thức như một **bài toán tối ưu có ngân sách, điều kiện theo đầu vào**.

**Hình thức hóa:** bài toán *budgeted maximum coverage* trên hàm điểm phân biệt `u(t | x, C)`. Hàm này **submodular** → thuật toán tham lam có bảo đảm xấp xỉ `1 − 1/e`. Điều này cho bạn một **chỗ bám lý thuyết**, thứ mà hội đồng ThS đánh giá cao.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | **Trung bình–Cao** (chọn lọc đã có trong KGQA/RAG; nhưng mục tiêu *contrastive discriminability* cho ED là mới) |
| Độ khó | Trung bình |
| Phù hợp ThS | ★★★★★ |

**Lý do phù hợp:** phát biểu sạch sẽ, ablation hiển nhiên (toàn bộ tri thức / tri thức ngẫu nhiên / top-k / tham lam submodular), sinh ra bảng kết quả mạnh.

---

## G2 — Sinh prompt tương phản cho các cặp loại dễ nhầm ⭐

**Nội dung:** Thay vì mô tả từng loại ứng viên một cách biệt lập, hãy tính **hiệu ontology (ontology diff)** giữa top-k loại dễ nhầm và chỉ diễn ngôn hóa **những dữ kiện phân biệt**.

Ví dụ: `Robbery` vs `Kidnapping` — giống hệt nhau trên `{CoSuper: Crime, CAUSEDBY → Arrest}`; prompt phải nói ra **cái gì tách chúng ra**, chứ không phải cái gì chung.

**Vì sao là khoảng trống:** Đây là **lời giải trực tiếp cho error #1 của OntoED**, và nó **về mặt cấu trúc là bất khả thi** với phương pháp dựa trên nhúng: *phép trung bình không thể biểu đạt "điều gì làm chúng khác nhau"*. Khả năng này chỉ xuất hiện ngay khi tri thức trở thành văn bản ký hiệu.

→ Câu chuyện khoa học rất mạnh: **việc đổi biểu diễn mua được một NĂNG LỰC MỚI, không chỉ một giao diện mới.**

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | **Cao** (tôi chưa thấy contrastive ontology-diff prompting cho ED) |
| Độ khó | Trung bình |
| Phù hợp ThS | ★★★★★ |

**→ Đây nên là đóng góp chủ đạo của luận văn.** Ghép tự nhiên với G1 thành một đóng góp mạch lạc.

---

## G3 — Duyệt đường đi đa bước, diễn ngôn hóa thành chuỗi suy luận

**Nội dung:** Thay thế phép lan truyền vector 1-hop của Eq. 6 bằng: liệt kê đường đi tường minh (độ sâu 1–3) → chấm điểm đường đi (độ liên quan × phạt độ dài × độ tin cậy cạnh) → **diễn ngôn hóa chính dẫn xuất**: *"Attack thường gây ra Bodily-Harm, và Bodily-Harm thường xảy ra trước Cure"* — như một tiền đề kiểu Chain-of-Thought, thay vì một danh sách bộ ba phẳng.

**Vì sao là khoảng trống:** OntoED chỉ chạm tới cấu trúc đa bước bằng cách **vật chất hóa bao đóng bắc cầu** vào `O`, và **làm mất dẫn xuất** (L8). Duyệt tường minh cho bạn tri thức đa bước **cộng thêm** khả năng truy vết — đúng thứ đề cương §1.3 của bạn cam kết.

> **⚠️ Cảnh báo từ L1:** với ~54 cạnh nhân quả/thời gian trên 100 loại, đường đi độ dài ≥ 2 qua **cạnh có thông tin** sẽ rất hiếm. Phần lớn đường đi sẽ đi vòng qua CoSuper (vô thông tin).
>
> **→ HÃY ĐO THỐNG KÊ ĐƯỜNG ĐI TRÊN ONTOEVENT TRƯỚC KHI CAM KẾT VÀO HƯỚNG NÀY.** Nếu đồ thị quá thưa, đổi khung thành: *làm giàu ontology (LLM đề xuất cạnh + thẩm định thủ công trên mẫu) → rồi mới duyệt*.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Trung bình–Cao |
| Độ khó | Trung bình–Cao (bùng nổ đường đi; cần cắt tỉa; CoT có thể **không** thắng mô tả phẳng) |
| Phù hợp ThS | ★★★★ |

**→ Nên đóng khung như một *chiều ablation*** (độ sâu hop 0/1/2; dạng đường đi vs dạng bộ ba) để **kết quả âm tính vẫn là phát hiện công bố được**.

---

## G4 — Thẩm định ký hiệu đầu ra của LLM (khép kín vòng neuro-symbolic)

**Nội dung:** LLM đề xuất phân phối trên các loại; sau đó một **reasoner** kiểm tra dự đoán đối chiếu với tiên đề ontology trong **ngữ cảnh toàn văn bản** — tính nhất quán subtype/supertype, tính rời nhau (disjointness), trật tự thời gian so với các sự kiện khác đã phát hiện trong cùng văn bản — rồi **bác bỏ hoặc xếp hạng lại**.

**Vì sao là khoảng trống:** Tầng ký hiệu của OntoED **chỉ chính quy hóa lúc huấn luyện**; không có gì ràng buộc lúc suy luận. Đây là **chiều còn lại** của tích hợp neuro-symbolic và thực sự còn ít được khai phá trong ED.

Ngoài ra nó xử lý mối lo "ảo giác" (hallucination) trong đề cương §1.1 của bạn **bằng một cơ chế thật**, thay vì bằng hy vọng. Lợi ích kèm theo: dùng chính nó để **phơi bày các bất nhất quán ở L2**.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | **Cao** |
| Độ khó | Trung bình–Cao (cần một tập tiên đề *nhất quán* → phải sửa L2 trước; cần dữ liệu đa sự kiện mức văn bản — OntoEvent có, vì nó gắn với văn bản) |
| Phù hợp ThS | ★★★★ |

**→ Đóng góp thứ hai xuất sắc.** Nên giới hạn phạm vi ở tầng **re-ranking**, đừng làm reasoner DL đầy đủ.

---

## G5 — Độ bền với nhiễu ontology + nâng cấp có trọng số tin cậy

**Nội dung:**
- **(a)** Kiểm toán thủ công một mẫu phân tầng (~200–300) quan hệ E-E của OntoEvent và **báo cáo precision** — chưa ai làm.
- **(b)** Tiêm nhiễu có kiểm soát: hạ precision ontology từ 0 → 50% và đo mức suy giảm ED.
- **(c)** Thay phép lifting ngây thơ (L3) bằng lifting có ngưỡng support/confidence; trọng số hóa việc chọn tri thức theo độ tin cậy cạnh.

**Vì sao là khoảng trống:** Toàn bộ dòng công trình OntoED đặt trên quan hệ silver-standard với **con số 0 về đo lường chất lượng** (L9, L3). Một đường cong độ bền thì **rẻ, chặt chẽ, và giảm rủi ro cho toàn bộ luận văn** — bạn biết được mức cải thiện của mình phụ thuộc bao nhiêu vào chất lượng ontology **trước khi** xây mọi thứ lên trên nó.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Trung bình (nghiên cứu độ bền được tôn trọng, không hào nhoáng) |
| Độ khó | **Thấp** |
| Phù hợp ThS | ★★★★★ (như một **chương hỗ trợ**) |

**→ Phản biện rất thích chương này. Hãy làm SỚM — nó mang tính chẩn đoán.**

---

## G6 — Tách bạch đóng góp của phân cấp với đóng góp của nhân quả/thời gian

**Nội dung:** Ablation độc lập từng nguồn tri thức: chỉ-taxonomy / chỉ-CoSuper / chỉ-thời gian / chỉ-nhân quả / tất cả.

Theo L1, **dự đoán của tôi là phân cấp mang phần lớn tín hiệu, còn đóng góp nhân quả/thời gian là nhỏ** trên OntoEvent.

**Vì sao là khoảng trống:** OntoED **không bao giờ tách** hai nguồn này, dù câu chuyện nhân quả/thời gian là toàn bộ khung diễn ngôn của nó. Nếu bạn chỉ ra được rằng đóng góp chủ đạo thực chất là taxonomy, **đó là một phát hiện về cả lĩnh vực**, không chỉ về hệ thống của bạn.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Trung bình (dưới dạng đóng góp phân tích-phê phán) |
| Độ khó | **Thấp** |
| Phù hợp ThS | ★★★★★ |

**→ Gần như miễn phí, giá trị phản biện cao, và cho bạn biết nên đầu tư phần công sức còn lại vào đâu.**

---

## G7 — Chấm điểm prompt có hiệu chuẩn và chuẩn hóa độ dài

**Nội dung:** Thiết kế chấm điểm trong §2.1 đề cương của bạn có một vấn đề đã biết: prompt khác độ dài / khác cấu trúc cho từng loại làm cho log-likelihood **không so sánh được với nhau**. Cần hiệu chuẩn PMI / contextual calibration (Zhao et al. 2021 — đã có trong danh mục tham khảo [12] của bạn; Holtzman et al. về surface-form competition).

**Vì sao quan trọng:** Đây **không thực sự là khoảng trống nghiên cứu** — nó là một vấn đề đã giải và bạn phải áp dụng cho đúng. Nhưng **nếu không làm, kết quả của bạn không hợp lệ**, và bất kỳ phản biện nào nắm lĩnh vực sẽ hỏi.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | **Thấp** |
| Độ khó | Thấp–Trung bình |
| Phù hợp ThS | ★★★ (chương phương pháp bắt buộc) |

**→ KHÔNG được bán cái này như tính mới.**

---

## G8 — ED đầu-cuối trung thực (nhận diện trigger + phân loại) ⚠️

**Nội dung:** OntoED báo cáo **Trigger Identification** và **Event Classification** **tách biệt** (Bảng 4). Phần lớn bài báo prompting LLM chỉ làm phân loại **khi đã cho trigger vàng (gold trigger)** — một bài toán **dễ hơn đáng kể**.

**⚠️ VÌ SAO QUAN TRỌNG:** Nếu bạn đánh giá "phân loại khi đã cho trigger" rồi đem so với Bảng 5 của OntoED, **phép so sánh là KHÔNG HỢP LỆ và hội đồng sẽ phát hiện.**

Bạn buộc phải chọn một trong hai:
- **(a)** Làm nhận diện span đầy đủ bằng LLM, hoặc
- **(b)** Giới hạn tường minh phạm vi ở "phân loại khi đã cho trigger", **và tự chạy lại OntoED dưới đúng thiết lập đó**.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Trung bình (dùng ontology cung cấp trigger lexicalization cho từng loại là đóng góp hợp lý) |
| Độ khó | Trung bình (trích xuất span từ đầu ra LLM + căn chỉnh rất lắt nhắt) |
| Phù hợp ThS | ★★★★ (**bắt buộc** để so sánh được) |

**→ Lựa chọn (b) là an toàn; lựa chọn (a) thêm tính mới.**

---

## G9 — Đánh giá có kiểm soát nhiễm dữ liệu

**Nội dung:** OntoEvent dẫn xuất từ ACE-2005/Wikipedia/MAVEN. Cần: probe ghi nhớ (cho LLM một tiền tố — nó có hoàn thành đúng câu không?), kiểm thử nhiễu loạn (hoán đổi thực thể, diễn giải lại), và một tập held-out nhỏ **mới gán nhãn**.

**Vì sao là khoảng trống:** Tuyên bố "LLM zero-shot trên một bộ dữ liệu năm 2005" ngày càng khó bảo vệ. Làm chặt điểm này **phân biệt luận văn của bạn** với rất nhiều bài LLM-ED không làm.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Trung bình |
| Độ khó | Thấp–Trung bình |
| Phù hợp ThS | ★★★★ (chương tạo độ tin cậy) |

---

## G10 — Gắn kết loại sự kiện mới vào ontology (open-vocabulary)

**Nội dung:** "Zero-shot" của OntoED đòi hỏi loại mới **phải đã được liên kết sẵn** trong `O` (L6). Một phát biểu mạnh hơn: chỉ cho **tên loại + định nghĩa một dòng**, để LLM **đề xuất điểm gắn kết ontology** (cha, cạnh before/after/cause tới các loại đã có), thẩm định bằng reasoner, rồi mới chạy phát hiện.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | **Cao** |
| Độ khó | **Cao** (lỗi chồng lỗi; đánh giá thực sự khó) |
| Phù hợp ThS | ★★ |

**→ Quá rủi ro làm đóng góp chính trong 9 tháng. Rất hợp làm phần *Hướng phát triển*, hoặc một proof-of-concept nhỏ.**

---

## G11 — Retrieve-then-rerank để bài toán chạy nổi

**Nội dung:** Tầng truy hồi rẻ (dense embedding + tiên nghiệm ontology) thu hẹp 100 loại → top-5/10; LLM chỉ chấm điểm ngần đó. Báo cáo **recall@k của bộ truy hồi** như một kết quả riêng.

| Tiêu chí | Đánh giá |
|---|---|
| Tính mới | Thấp (mẫu hình IR chuẩn) |
| Độ khó | Thấp |
| Phù hợp ThS | ★★★ (hạ tầng, không phải đóng góp) |

**→ Nhưng nếu không có nó, thực nghiệm của bạn có thể KHÔNG ĐỦ KINH PHÍ/THỜI GIAN để chạy (L10). Xây cái này TRƯỚC TIÊN.**

---

# PHẦN 4 — XẾP HẠNG CÁC HƯỚNG

## 🥇 Nhóm 1 — Lõi luận văn (bắt buộc làm)

### 1. G1 + G2 — Sinh prompt từ ontology, thích nghi ngữ cảnh và tương phản

**Đây chính là luận văn của bạn.**

Đây là chỗ **duy nhất** mà "suy luận ontology + sinh prompt" thắng "nhúng ontology" vì một **lý do cấu trúc**, chứ không phải chỉ vì LLM to hơn: *phép trung bình không thể biểu đạt sự tương phản, còn văn bản thì có thể.*

Nó tấn công trực diện error #1 mà chính OntoED báo cáo. Phạm vi gọn, hình thức hóa được (budgeted submodular selection), và sinh ra lưới ablation sạch.

### 2. G5 + G6 — Kiểm toán chất lượng ontology, đường cong độ bền với nhiễu, và phân rã nguồn tri thức

Rẻ, chặt chẽ, giảm rủi ro, và sinh ra phát hiện về **cả lĩnh vực** chứ không chỉ về hệ thống của bạn.

**→ Chạy những thứ này TRƯỚC.** Riêng G6 sẽ cho bạn biết có nên đầu tư vào duyệt nhân quả/thời gian hay không.

---

## 🥈 Nhóm 2 — Đóng góp thứ hai (chọn một)

### 3. G4 — Thẩm định / xếp hạng lại đầu ra LLM bằng ký hiệu

Tính mới cao nhất trong số các phương án khả thi; khép kín vòng neuro-symbolic theo chiều OntoED bỏ ngỏ; hiện thực hóa yêu cầu truy vết trong đề cương §1.3.

### 4. G3 — Diễn ngôn hóa đường đi đa bước

Hấp dẫn, nhưng **bị chặn bởi L1**. Đo thống kê đường đi trước khi cam kết. Đóng khung như một chiều ablation để kết quả âm tính vẫn báo cáo được.

---

## 🥉 Nhóm 3 — Bắt buộc, nhưng không phải đóng góp

**5.** G8 (khả năng so sánh — **không thương lượng**), G9 (độ tin cậy), G7 và G11 (tính đúng đắn và khả năng chi trả).

---

## Nhóm 4 — Hướng phát triển

**6.** G10 (gắn kết loại mới, open-vocabulary). Nêu ở phần kết luận; **đừng xây luận văn lên nó**.

---

# PHẦN 5 — ĐỀ XUẤT KHUNG LUẬN VĂN

## Ba đóng góp

### Đóng góp 1 — ODPG: khung sinh prompt dẫn dắt bởi ontology

Pipeline: **duyệt (traversal) → chọn lọc có ngân sách và có tính phân biệt (budgeted discriminative selection) → diễn ngôn hóa (verbalisation)**.

Được **tham số hóa** theo: độ sâu hop, ngân sách token, chiến lược chọn lọc, và mẫu diễn ngôn hóa.

> Điều này khớp chính xác với "pipeline sinh prompt có tham số hóa" mà bạn đã cam kết trong đề cương §1.2.

### Đóng góp 2 — Prompt tương phản để khử nhập nhằng

Dẫn xuất từ **hiệu vùng láng giềng ontology**, nhắm vào các cặp loại dễ nhầm.

### Đóng góp 3 — Nghiên cứu thực nghiệm phê phán về tri thức ontology sự kiện

Kiểm toán precision quan hệ + đường cong độ bền với nhiễu + phân rã đóng góp của phân cấp vs nhân quả vs thời gian.

---

## Các baseline BẮT BUỘC phải có

Ngoài việc tái lập OntoED:

| # | Baseline | Vai trò |
|---|---|---|
| 1 | LLM zero-shot thuần | Sàn dưới |
| 2 | **LLM với prompt thủ công được tối ưu kỹ** | Đề cương §2.2 của bạn đã nêu đúng đây là yêu cầu công bằng |
| 3 | ICL với demonstration truy hồi bằng kNN | Đối thủ mạnh không dùng ontology |
| 4 | Prompt chỉ có tên loại | Tách bạch đóng góp của ngữ nghĩa nhãn (L7) |
| 5 | **Prompt tri thức NGẪU NHIÊN ở cùng ngân sách token** | ⭐ **TỐI QUAN TRỌNG** |

> **Về baseline #5:** đây là thứ chứng minh rằng mức cải thiện đến từ **ĐÚNG tri thức**, chứ không phải từ **NHIỀU token hơn**.
>
> **Không có nó, đóng góp của luận văn không được thiết lập.**

---

# PHẦN 6 — HAI VIỆC CẦN CHỐT NGAY

### ❶ Phạm vi đa ngôn ngữ so với tên đề tài đã đăng ký

(xem phần cảnh báo đầu tài liệu). Cần trao đổi với PGS.TS. Trần Trọng Hiếu.

### ❷ Đánh giá tiểu nhiệm vụ ED nào (G8)

Quyết định **trước khi viết bất kỳ dòng code nào** — nó quyết định toàn bộ chương kết quả.

- Phương án (a): nhận diện span đầy đủ bằng LLM → tính mới cao hơn, rủi ro kỹ thuật cao hơn
- Phương án (b): giới hạn ở "phân loại khi cho trigger" + **tự chạy lại OntoED dưới cùng thiết lập** → an toàn, vẫn hợp lệ

---

# PHỤ LỤC A — Thứ tự thực hiện đề xuất

| Thứ tự | Công việc | Khoảng trống | Lý do làm trước |
|---|---|---|---|
| 1 | Tái lập OntoED trên OntoEvent | – | Có baseline và hiểu mã nguồn |
| 2 | **Đo thống kê đồ thị ontology** (bậc đỉnh, số đường đi theo độ sâu, tỉ lệ loại cạnh) | L1, G3 | **Quyết định có làm traversal đa bước hay không** |
| 3 | **Kiểm toán mẫu 200–300 quan hệ E-E** | G5(a) | Biết chất lượng nền trước khi xây |
| 4 | Ablation nguồn tri thức trên OntoED | G6 | Biết nên đầu tư vào đâu |
| 5 | Xây retrieve-then-rerank | G11, L10 | Không có → thực nghiệm không chạy nổi |
| 6 | Xây ODPG v1 (traversal + chọn lọc + verbalise) | G1 | Đóng góp chính |
| 7 | Thêm prompt tương phản | G2 | Đóng góp chính |
| 8 | Hiệu chuẩn điểm số | G7 | Đảm bảo kết quả hợp lệ |
| 9 | Thẩm định ký hiệu / re-ranking | G4 | Đóng góp thứ hai |
| 10 | Nghiên cứu độ bền với nhiễu | G5(b,c) | Chương hỗ trợ |
| 11 | Kiểm soát nhiễm dữ liệu | G9 | Chương độ tin cậy |

---

# PHỤ LỤC B — Bảng tổng hợp khoảng trống

| Mã | Khoảng trống | Tính mới | Độ khó | Phù hợp ThS | Nhóm |
|---|---|---|---|---|---|
| **G1** | Chọn lọc tri thức theo ngữ cảnh, có ngân sách | TB–Cao | TB | ★★★★★ | 🥇 |
| **G2** | Prompt tương phản cho cặp loại dễ nhầm | **Cao** | TB | ★★★★★ | 🥇 |
| G3 | Duyệt đa bước + diễn ngôn hóa chuỗi suy luận | TB–Cao | TB–Cao | ★★★★ | 🥈 |
| **G4** | Thẩm định ký hiệu đầu ra LLM | **Cao** | TB–Cao | ★★★★ | 🥈 |
| **G5** | Độ bền với nhiễu ontology + lifting có tin cậy | TB | **Thấp** | ★★★★★ | 🥇 |
| **G6** | Tách phân cấp vs nhân quả/thời gian | TB | **Thấp** | ★★★★★ | 🥇 |
| G7 | Hiệu chuẩn & chuẩn hóa độ dài khi chấm điểm | Thấp | Thấp–TB | ★★★ | 🥉 |
| G8 | ED đầu-cuối trung thực (trigger + phân loại) | TB | TB | ★★★★ | 🥉 |
| G9 | Đánh giá kiểm soát nhiễm dữ liệu | TB | Thấp–TB | ★★★★ | 🥉 |
| G10 | Gắn kết loại mới (open-vocabulary) | **Cao** | **Cao** | ★★ | Tương lai |
| G11 | Retrieve-then-rerank | Thấp | Thấp | ★★★ | 🥉 |
