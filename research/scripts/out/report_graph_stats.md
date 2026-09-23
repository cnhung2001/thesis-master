# Cong 1 - Phan A: Thong ke do thi ontology OntoEvent

*Sinh tu dinh nghia schema trong phu luc bai bao OntoED (Bang 7, 8, 9 - arXiv:2105.10922v4). Khong can tai dataset.*


## 1. Ket luan mot dong

> **Chi 4.8% canh muc loai mang thong tin thoi gian/nhan qua. 10.9% cac cap loai cung supertype co DIFF RONG tren canh E-E.**


## 2. Thong ke canh

| Hang muc | So luong |
|---|---|
| Subtype | 100 |
| Supertype | 13 |
| BEFORE | 18 |
| AFTER | 10 |
| EQUAL | 20 |
| CAUSE | 4 |
| CAUSEDBY | 5 |
| **Tong canh thoi gian/nhan qua** | **57** |
| CoSuper (vo huong) | 467 |
| CoSuper (co huong) | 934 |
| SubSuper + SuperSub | 200 |
| **Tong canh muc loai (co huong)** | **1191** |
| **Ti le canh MANG THONG TIN** | **4.8%** |

### 2.1. CoSuper theo tung supertype

| Supertype | #Subtype | #Cap CoSuper |
|---|---|---|
| Business | 5 | 10 |
| Cause-Effect | 7 | 21 |
| Commerce | 5 | 10 |
| Conflict | 18 | 153 |
| Contact | 6 | 15 |
| Crime | 3 | 3 |
| Justice | 16 | 120 |
| Life | 11 | 55 |
| Movement | 8 | 28 |
| Natural-Disaster | 3 | 3 |
| Personnel | 6 | 15 |
| Proecess | 4 | 6 |
| Transaction | 8 | 28 |

## 3. Bac dinh tren canh thoi gian/nhan qua

| Chi so | Gia tri |
|---|---|
| Loai KHONG co canh T/C nao | 23 / 100 (23.0%) |
| Bac trung binh (toan bo) | 1.14 |
| Bac trung binh (chi loai co canh) | 1.48 |
| Bac cao nhat | Conflict.Protest (8) |

### 3.1. Top 15 loai co bac cao nhat

| Loai su kien | Bac T/C |
|---|---|
| Conflict.Protest | 8 |
| Justice.Arrest | 6 |
| Justice.Convict | 4 |
| Conflict.Attack | 3 |
| Conflict.Killing | 3 |
| Movement.Arriving | 3 |
| Business.End-Org | 2 |
| Commerce.Commerce-Buy | 2 |
| Conflict.Besieging | 2 |
| Conflict.Use-Firearm | 2 |
| Justice.Criminal-Investigation | 2 |
| Justice.Extradition | 2 |
| Justice.Legal-Rulings | 2 |
| Justice.Sentence | 2 |
| Justice.Sue | 2 |

## 4. DIFF COVERAGE (ket qua quan trong nhat)

Xet moi cap subtype **cung supertype** - day la tap cac cap de nham ve mat cau truc, va la noi loi #1 cua OntoED sinh ra.

| Chi so | Gia tri |
|---|---|
| So cap xem xet | 467 |
| **Cap co DIFF RONG** | **51 (10.9%)** |
| Trong do ca hai deu khong co canh T/C nao | 40 |
| **Cap co DIFF <= 2 canh** | **298 (63.8%)** |

Danh sach day du: `out/empty_diff_pairs.csv`


### 4.0. Phan bo kich thuoc DIFF

Chi so 'diff rong' mot minh chua du trung thuc: mot cap co diff = 1 canh cung gan nhu khong the phan biet duoc trong thuc te. Bang duoi cho thay buc tranh day du.

| Kich thuoc DIFF | So cap | % | Luy ke % |
|---|---|---|---|
| 0 | 51 | 10.9 | 10.9 |
| 1 | 91 | 19.5 | 30.4 |
| 2 | 156 | 33.4 | 63.8 |
| 3 | 94 | 20.1 | 83.9 |
| 4 | 27 | 5.8 | 89.7 |
| 5 | 11 | 2.4 | 92.1 |
| 6 | 5 | 1.1 | 93.1 |
| 7 | 9 | 1.9 | 95.1 |
| 8 | 10 | 2.1 | 97.2 |
| 9 | 8 | 1.7 | 98.9 |
| 10 | 3 | 0.6 | 99.6 |
| 11 | 2 | 0.4 | 100.0 |

### 4.1. Cac cap de nham dien hinh co DIFF = 0

| Supertype | Loai A | Loai B |
|---|---|---|
| Cause-Effect | Cause-Change-Of-Position-On-A-Scale | Cause-Change-Of-Strength |
| Cause-Effect | Cause-Change-Of-Position-On-A-Scale | Cause-To-Amalgamate |
| Cause-Effect | Cause-Change-Of-Position-On-A-Scale | Cause-To-Be-Included |
| Cause-Effect | Cause-Change-Of-Position-On-A-Scale | Cause-To-Make-Progress |
| Cause-Effect | Cause-Change-Of-Strength | Cause-To-Amalgamate |
| Cause-Effect | Cause-Change-Of-Strength | Cause-To-Be-Included |
| Cause-Effect | Cause-Change-Of-Strength | Cause-To-Make-Progress |
| Cause-Effect | Cause-To-Amalgamate | Cause-To-Be-Included |
| Cause-Effect | Cause-To-Amalgamate | Cause-To-Make-Progress |
| Cause-Effect | Cause-To-Be-Included | Cause-To-Make-Progress |
| Conflict | Conquering | Defending |
| Conflict | Conquering | Quarreling |
| Conflict | Conquering | Violence |
| Conflict | Defending | Quarreling |
| Conflict | Defending | Violence |
| Conflict | Military-Operation | Releasing |
| Conflict | Military-Operation | Rescuing |
| Conflict | Military-Operation | Sending |
| Conflict | Military-Operation | Terrorism |
| Conflict | Quarreling | Violence |
| Conflict | Releasing | Rescuing |
| Conflict | Releasing | Sending |
| Conflict | Releasing | Terrorism |
| Conflict | Rescuing | Sending |
| Conflict | Rescuing | Terrorism |
| Conflict | Sending | Terrorism |
| Contact | Broadcast | Come-Together |
| Contact | Broadcast | Communication |
| Contact | Broadcast | Contact |
| Contact | Broadcast | Correspondence |

### 4.2. Y nghia

Voi nhung cap nay, do thi quan he E-E **khong cung cap bat ky dau hieu phan biet nao**. Suy ra:

1. Khoi prompt tuong phan (G2) **khong the** xay chi tren canh E-E.

2. Bat buoc phai dung **tri thuc da nguon**: ten loai + gloss, lexicalization (trigger), exemplar tuong phan.

3. Loi #1 ma OntoED tu bao cao (Robbery vs Kidnapping) khong phai tai nan - no la **he qua cau truc tat yeu**.


## 5. Kiem tra nhat quan tien de (han che L2)

| Kiem tra | Ket qua |
|---|---|
| So thanh phan EQUAL sau bao dong bac cau | 12 |
| Thanh phan gop > 2 loai | 2 |
| Chu trinh trong do thi BEFORE | 0 |
| Mau thuan EQUAL/BEFORE | 0 |

**Cac lop tuong duong bi gop sai:**

- `9 loai`: Conflict.Attack, Conflict.Besieging, Conflict.Conquering, Conflict.Defending, Conflict.Killing, Conflict.Protest, Conflict.Quarreling, Conflict.Use-Firearm, Conflict.Violence
- `3 loai`: Movement.Body-Movement, Movement.Transport-Person, Movement.Traveling

> `transitiveOP(EQUAL)` ep cac loai tren thanh MOT lop tuong duong. Vi du hau qua: cac loai co so instance chenh nhau hang chuc lan va ngu nghia hoan toan khac nhau bi coi la 'xay ra dong thoi'.


## 6. Thong ke duong di (lien quan G3)

Chi dem duong di **don** di qua canh thoi gian/nhan qua (bo qua CoSuper va phan cap).

| Do dai duong di | So luong |
|---|---|
| 1 | 114 |
| 2 | 148 |
| 3 | 160 |

> Neu so duong di do dai >= 2 qua nho so voi 100 loai, thi traversal da buoc (G3) khong co du vat lieu de hoat dong, va nen ha xuong thanh mot chieu ablation thay vi mot dong gop.


## 7. Viec tiep theo

- [ ] Chay `lex_diff_coverage.py` de do DIFF COVERAGE tren nguon **lexicalization** (can tai dataset OntoEvent)

- [ ] Doi chieu: nguon nao (edges / name / lex / exemplar) phu duoc bao nhieu % cac cap de nham

- [ ] Quyet dinh: co giu traversal da buoc (G3) lam dong gop khong

