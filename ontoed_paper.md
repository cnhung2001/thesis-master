# OntoED: Low-resource Event Detection with Ontology Embedding

**Authors:** Shumin Deng¹², Ningyu Zhang¹², Luoqiu Li¹², Hui Chen³, Huaixiao Tou³, Mosha Chen³, Fei Huang³, Huajun Chen¹²  
**Affiliations:** ¹²Zhejiang University & AZFT Joint Lab for Knowledge Engine / Hangzhou Innovation Center, ³Alibaba Group  
**Source:** arXiv:2105.10922v4 [cs.IR] — 4 Apr 2022  
**Code & Dataset:** https://github.com/231sm/Reasoning_In_EE

---

## 1. Abstract

Event Detection (ED) aims to identify **event trigger words** from text and classify them into event types. Most existing methods rely heavily on training instances and ignore correlations between event types, making them prone to data scarcity and unable to handle new unseen event types.

**OntoED** reformulates ED as a process of **event ontology population**: linking event instances to pre-defined event types in an event ontology, with ontology embedding. Key ideas:
- Enrich event ontology with linkages among event types
- Leverage and propagate correlation knowledge from data-rich to data-poor event types
- Handle new unseen event types by establishing linkages to existing ones

---

## 2. Problem & Motivation

### 2.1 Low-resource Challenges in ED
1. **Maldistribution of samples**: e.g., in FewEvent dataset, *Attack* has 4,816 instances while *Riot* has only 30.
2. **New unseen event types**: Real-world applications evolve, requiring models to handle completely new types without re-annotation.

### 2.2 Limitations of Prior Work
- Supervised models (DMCNN, JRNN, JMEE) overfit in low-resource scenarios.
- Meta-learning approaches (few-shot ED) ignore implicit correlations among event types.
- Zero-shot ED (ZSEE/Huang et al., 2018) only considers intra-structure of events, not inter-structure correlations.

---

## 3. Problem Formulation

ED is reformulated as **iterative event ontology population**:

- **Input:** Event ontology `O` with event type set `E = {eᵢ | i ∈ [1, Nₑ]}`, corpus `T = {Xᵢ | i ∈ [1, K]}`
- **Goal:** Establish linkages between event types and instances; predict trigger index `t` and event label `eᵢ` for each instance.

### Event-Event Relation Set `R = R_H ⊔ R_T ⊔ R_C`

| Relation Set | Relations | Type |
|---|---|---|
| `R_H` | SUBSUPER, SUPERSUB, COSUPER | Hierarchical (subevent) |
| `R_T` | BEFORE, AFTER, EQUAL | Temporal |
| `R_C` | CAUSE, CAUSEDBY | Causal |

---

## 4. Model: OntoED

OntoED consists of **three modules**:

```
[1. Event Detection]  →  [2. Event Ontology Learning]  →  [3. Event Correlation Inference]
(Ontology Population)       (Ontology Embedding)              (New Correlations)
```

### 4.1 Module 1 — Event Detection (Ontology Population)

#### Instance Encoder
- Uses pre-trained **BERT** to obtain contextual representation `Xᵢᵗ` for trigger token `xᵢᵗ`
- `[CLS]` token embedding used as sentence-level representation `Xᵢ`
- The encoder is **pluggable** (can be replaced with other models)

#### Class Encoder (Prototypical Networks)
- Event types represented as **prototypes** (proven robust for low-resource ED)
- Prototype `Pₖ` for event type `eₖ` = average of its instance embeddings:

$$P_k = \frac{1}{N_k} \sum_{i=1}^{N_k} X_i$$

#### Event Detector
- Each token treated as a trigger candidate
- Probability computed via Euclidean distance to prototypes:

$$P(y = e_k) = \frac{\exp(-\|X_i^t - P_k\|)}{\sum_{j=1}^{N_e} \exp(-\|X_i^t - P_j\|)}$$

- Loss: **cross-entropy** `L_ED`

#### Instance Relation Extractor
- For instance pair `(Xᵢ, Xⱼ)`, interaction embedding:  
  `Xᵢⱼᵖ = [Xᵢ, Xⱼ, Xᵢ⊙Xⱼ, Xᵢ−Xⱼ]`
- Probability of relation `rₖ ∈ R` computed via softmax
- Loss: **cross-entropy** `L_RE`

#### Combined Loss
$$\mathcal{L}_{OP} = \gamma \mathcal{L}_{ED} + (1 - \gamma) \mathcal{L}_{RE}$$

---

### 4.2 Module 2 — Event Ontology Learning

#### Ontology Completion
- **Instance-to-class linking:** `(Sᵢ, triggerIs, xᵢᵗ)` and `(Sᵢ, instanceOf, eᵢ)`
- **Class-to-class linking:** Upgrade instance relation `r` between `(Xᵢ, Xⱼ)` to type level `(eᵢ, r, eⱼ)`; link subtypes to supertypes via SUBSUPER/COSUPER

#### Ontology Embedding
- For triple `ℓ = (eₕ, r, eₜ) ∈ O`, propagate prototype `Pₕ` to `Pₜ` via relation transformation matrix `Mᵣ ∈ ℝᵈˣᵈ`
- Aggregate from all head event types:

$$P_t^* = \sum_{(e_h^i, r_i, e_t) \in \mathcal{O}_\ell} P_h^i M_{r_i}$$

- Weighted average update:

$$P_t = \lambda P_t + (1 - \lambda) P_t^*$$

- Truth value for triple `(eₕ, r, eₜ)`:

$$\phi(e_h, r, e_t) = \sigma(P_h^\top M_r P_t)$$

- Loss: `L_OL` (cross-entropy over all triples in O)

---

### 4.3 Module 3 — Event Correlation Inference

Infers **new event correlations** from existing ones using **OWL2 Object Property Axioms**:

| Object Property Axiom | Rule Form | Relation Constraint |
|---|---|---|
| `subOP(r1, r2)` | `(eᵢ, r2, eⱼ) ← (eᵢ, r1, eⱼ)` | `Mᵣ₁ = Mᵣ₂` |
| `inverseOP(r1, r2)` | `(eᵢ, r1, eⱼ) ← (eⱼ, r2, eᵢ)` | `Mᵣ₁Mᵣ₂ = I` |
| `transitiveOP(r)` | `(eᵢ, r, eₖ) ← (eᵢ, r, eⱼ) ∧ (eⱼ, r, eₖ)` | `MᵣMᵣ = Mᵣ` |

**Groundings applied in OntoEvent:**

| Axiom | Applied To |
|---|---|
| `subOP` | (CAUSE, BEFORE) |
| `inverseOP` | (SUBSUPER↔SUPERSUB), (BEFORE↔AFTER), (CAUSE↔CAUSEDBY) |
| `transitiveOP` | SUBSUPER, SUPERSUB, COSUPER, BEFORE, AFTER, EQUAL |

**Example inference:**  
`(e1, CAUSE, e2) → (e1, BEFORE, e2)`  
`(e1, BEFORE, e2) ∧ (e2, BEFORE, e3) → (e1, BEFORE, e3)`

Truth value `Fₚ` for grounding `g` based on Frobenius norm of relation matrix difference:

$$F_p = \frac{F_p^{max} - F_p^0}{F_p^{max} - F_p^{min}}, \quad F_p^0 = \|M_r^\dagger - M_r^\ddagger\|_F$$

Loss: `L_ER` (sum over all groundings for subOP, inverseOP, transitiveOP)

#### Final Loss
$$\mathcal{L} = \alpha \mathcal{L}_{OP} + \beta \mathcal{L}_{OL} + \mathcal{L}_{ER}$$

---

## 5. Dataset: OntoEvent

A **new ED dataset** with event-event correlations, introduced by this paper.

| Dataset | #Doc | #Instances | #SuperType | #SubType | #E-E Relations |
|---|---|---|---|---|---|
| ACE 2005 | 599 | 4,090 | 8 | 33 | None |
| TAC KBP 2017 | 167 | 4,839 | 8 | 18 | None |
| FewEvent | — | 70,852 | 19 | 100 | None |
| MAVEN | 4,480 | 111,611 | 21 | 168 | None |
| **OntoEvent** | **4,115** | **60,546** | **13** | **100** | **3,804** |

- Derived from MAVEN and FewEvent (Wikipedia / ACE-2005 / TAC-KBP-2017)
- **TCR** (Ning et al., 2018): extracts temporal & causal relations
- **JCL** (Wang et al., 2020a): extracts hierarchical relations

### 13 SuperTypes and 100 SubTypes (highlights)

| SuperType | Example SubTypes |
|---|---|
| Business | Collaboration, Declare-Bankruptcy, Merge-Org, Start-Org, End-Org |
| Cause-Effect | Causation, Influence, Cause-Change-Of-Strength |
| Conflict | Attack (3550), Killing (2030), Hostile-Encounter (3620), Protest, Terrorism |
| Justice | Arrest, Convict, Sentence, Acquit, Pardon, Legal-Rulings |
| Life | Death (1226), Marry (205), Divorce (65), Be-Born (128), Bodily-Harm (1255) |
| Movement | Arriving, Departing, Traveling, Transport-Person |
| Natural-Disaster | Catastrophe (3974), Damaging, Destroying |
| Personnel | Elect, Start-Position, End-Position, Change-Of-Leadership |
| Process | Process-Start (3275), Process-End (1730), Resolve-Problem |
| Transaction | Getting, Giving, Receiving, Earnings-And-Losses |

---

## 6. Experiments

### Hyperparameters
| Parameter | Value |
|---|---|
| Optimizer | SGD |
| Training iterations | 30,000 |
| Token embedding dim | 50 |
| Max sequence length | 128 |
| Dropout | 0.2 |
| Learning rate | 1×10⁻³ |
| γ (ED/RE balance) | 0.5 |
| λ (prototype update) | 0.5 |
| α (L_OP weight) | 1.5 |
| β (L_OL weight) | 1.0 |
| ψS / ψV / ψT | 0.5 / 0.5 / 1.0 |

Evaluation metric: **macro P/R** + **micro F1**

---

### 6.1 Overall Evaluation (Table 4)

Train/val/test split = 0.8/0.1/0.1. No unseen event types in test.

| Model | Trigger ID F1 | Event Classif. F1 |
|---|---|---|
| DMCNN | 64.15 | 63.72 |
| JRNN | 66.30 | 66.95 |
| JMEE | 61.87 | 68.07 |
| AD-DMBERT | 73.33 | 71.89 |
| OneIE | 73.68 | 71.77 |
| PathLM | 74.91 | 72.83 |
| **OntoED** | **77.29** | **74.92** |

---

### 6.2 Few-shot Evaluation (Table 5)

80% event types for train, 10% val, 10% test (unseen types in test). F1 at various data ratios:

| Model | 1% | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|
| MatchNet | 7.09 | 14.22 | 20.59 | 26.34 | 30.93 |
| ProtoNet | 8.18 | 15.25 | 21.74 | 27.75 | 32.21 |
| DMBPN | 11.25 | 20.03 | 27.69 | 33.13 | 38.06 |
| EKD | 35.82 | 44.51 | 49.64 | 52.79 | 55.95 |
| QAEE | 41.17 | 48.69 | 54.03 | 58.97 | 62.04 |
| RCEE | 42.58 | 50.06 | 56.51 | 60.79 | 63.98 |
| **OntoED** | **44.98** | **52.19** | **58.53** | **62.47** | **65.51** |

Key finding: OntoED needs only **20% training data** to match performance that DMBPN/EKD need 60% to achieve.

---

### 6.3 Zero-shot Evaluation (Table 6)

No instance data for training; only event type information used.

| Model | P | R | F1 |
|---|---|---|---|
| EKD | 32.58 | 31.77 | 32.17 |
| QAEE | 36.69 | 37.33 | 37.01 |
| RCEE | 37.45 | 36.83 | 37.14 |
| ZSEE | 40.92 | **44.18** | 43.02 |
| **OntoED** | **42.13** | 44.04 | **43.06** |

---

### 6.4 Ablation Study (Figure 5)

Removing modules from OntoED (F1 drop compared to full model):

| Setting | Overall ↓ | Few-shot ↓ | Zero-shot ↓ |
|---|---|---|---|
| w/o Correlation Inference | 10.9% | 15.9% | 28.1% |
| w/o Correlation Inference & Ontology Learning | 6.6%* | 8.1%* | 13.9%* |

> *Additional drop from also removing Ontology Learning on top of removing Correlation Inference.

**Conclusion:** Correlation Inference is the most critical module, especially in zero-shot settings.

---

## 7. Error Analysis

Three main error types:

1. **Similar event-event structures**: Event types with similar neighbor triples are hard to distinguish (e.g., *Robbery* and *Kidnapping* both share supertype *Crime* and `(*, CAUSE, Arrest)`).
2. **Wrong instance relations**: Errors in instance relation extraction propagate to event correlations.
3. **Ambiguous event mentions**: Same text triggers multiple event types (e.g., "47 died and 74 sustained serious injuries" → both *Die* and *Injure*).

---

## 8. Key Contributions

1. First work to **explicitly model correlations among event types** with event ontology for low-resource ED.
2. Novel **ontology embedding framework** combining symbolic rules with deep neural networks (neuro-symbolic approach).
3. New **OntoEvent dataset** with 60,546 instances, 13 supertypes, 100 subtypes, and 3,804 event-event relations.
4. Superior performance across **overall, few-shot, and zero-shot** ED settings.

---

## 9. Future Work

- Improve event ontology with more event correlations
- Explore whether low-resource ED can boost event correlation identification
- Develop more **neuro-symbolic methods** for ED

---

## 10. Key References

| Reference | Contribution |
|---|---|
| Chen et al., 2015 (DMCNN) | CNN-based ED baseline |
| Nguyen et al., 2016 (JRNN) | RNN-based joint ED |
| Devlin et al., 2019 (BERT) | Pre-trained encoder |
| Snell et al., 2017 (ProtoNet) | Prototypical networks for few-shot |
| Deng et al., 2020 (DMBPN) | Meta-learning for few-shot ED |
| Huang et al., 2018 (ZSEE) | Zero-shot ED with event ontology |
| Ning et al., 2018 (TCR) | Temporal & causal relation extraction |
| Wang et al., 2020a (JCL) | Joint constrained learning for event-event relations |
| Zhang et al., 2019 | Linear map assumption for KG embedding |
