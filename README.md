# kushneruk_nosql_2

Завдання 2: **Семантичний пошук за науковими статтями**.

## 1) Налаштування оточення

```powershell
cd "D:\HW Neoversity\VDB\kushneruk_nosql_2"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**WSL/Linux (без GPU) — легша установка, без CUDA-пакетів (~2 ГБ):**

```bash
cd /mnt/d/HW\ Neoversity/VDB/kushneruk_nosql_2
source .venv/bin/activate

# спочатку CPU-версія torch (для specter2 достатньо)
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# потім решта залежностей
python3 -m pip install -r requirements.txt
```

Створи `.env`:

```env
PINECONE_API_KEY=...
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

Завантаження датасету:

```powershell
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
# перемісти файл у data/
# очікується data/arxiv-metadata-oai-snapshot.json
```

## 2) Порядок запуску (строго по черзі)

```powershell
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

---

## 3) Відповіді: Частина 1.2

### 3.1 Pinecone vs Qdrant vs Chroma

**Pinecone** — managed cloud-сервіс: мінімум DevOps, швидкий старт, стабільний SLA для продакшену. Мінус — vendor lock-in та платний скейл.  
**Qdrant** — open-source, можна self-host або cloud, гнучкі payload-фільтри та хороший контроль над інфраструктурою.  
**Chroma** — найпростіший варіант для локальних прототипів/RAG демо, але менш зручний для масштабованих production-навантажень.

Що обирати:

- **Pinecone**: коли треба швидко в продакшен без адміністрування кластера.
- **Qdrant**: коли важливі контроль, open-source та гібрид self-host/cloud.
- **Chroma**: коли MVP/локальний експеримент або навчальна лаба.

Джерела:

- [Pinecone Docs](https://docs.pinecone.io/)
- [Qdrant Docs](https://qdrant.tech/documentation/)
- [Chroma Docs](https://docs.trychroma.com/)

### 3.2 Чому `allenai/specter2_base`, а не `all-MiniLM-L6-v2`

`SPECTER2` створена саме для **наукових документів** (academic papers): модель оптимізована для представлення статей і задач retrieval/recommendation/citation-aware близькості.  
`all-MiniLM-L6-v2` — сильна універсальна модель для загальних sentence embeddings, але вона не спеціалізована на науковому домені. Для arXiv-корпусу доменна спеціалізація зазвичай дає кращу релевантність.

Модель-картка:

- [allenai/specter2_base](https://huggingface.co/allenai/specter2_base)

### 3.3 Рекомендована метрика схожості і чому це важливо

Для нормалізованих ембеддингів практично використовують **cosine/dot product** (еквівалентні за ранжуванням при L2-нормі = 1).  
Це важливо, бо метрика індексу має відповідати тому, як модель формує embedding space; інакше зростає ризик поганої видачі.

---

## 4) Відповідь: Частина 1.3

### Чому cosine == dot для нормалізованих векторів

Для векторів `a` і `b`:

`cos(a,b) = (a·b) / (||a|| ||b||)`.

Якщо `||a|| = ||b|| = 1`, тоді:

`cos(a,b) = a·b`.

Отже, при `normalize_embeddings=True` сортування за cosine і dot дає однаковий порядок.

---

## 5) Відповіді: Частина 3 (пошук)

### 5.1 Чи збігаються топ-5 для cosine і dot?

Так, у нормалізованому просторі ранжування збігається, бо cosine і dot стають однаковими за значенням.

### 5.2 Чи відрізняється L2?

На нормалізованих векторах порядок часто близький, але можливі незначні перестановки через числові ефекти/реалізацію. Без нормалізації відмінність стає суттєвою.

### 5.3 Що було б без нормалізації?

Dot product почав би залежати від довжини вектора, не лише напряму. Це може “піднімати” нерелевантні документи з великою нормою embedding.

---

## 6) Відповіді: Частина 4 (chunking)

### 6.1 Яка стратегія дає більш осмислені чанки?

Semantic chunking зазвичай дає кращу когерентність, бо не ріже думку посеред речення.

### 6.2 Чи є розрізані речення і як це впливає?

У fixed-size часто є, і це погіршує semantic signal ембеддинга чанка.

### 6.3 Вплив overlap

Більший overlap:

- - краще покриття контексту на межах;
- - більше чанків, вища вартість індексації/зберігання.

---

## 7) Відповіді: Частина 5 (гібридний пошук)

### 7.1 Який метод кращий?

Залежить від запиту: BM25 кращий для точних термінів/імен, векторний — для перефразувань. Гібридний через RRF найстабільніший загалом.

### 7.2 Чому в гібриді є нові документи?

RRF піднімає документи, які стабільно присутні в обох списках навіть не на перших місцях. Це зменшує перекіс одного методу.

### 7.3 Вплив параметра `k` в RRF

- `k=1`: сильний вплив топ-позицій, агресивне переранжування.
- `k=60`: м’якше злиття, стабільніша видача.

---

## 8) Відповіді: Частина 6 (аналіз)

### 8.1 Семантичний vs BM25

BM25 виграє на точних запитах (`"BERT fine-tuning"`, авторські імена).  
Семантичний виграє на перефразуваннях і запитах без точних термінів.  
Правило: якщо запит термінологічний і “ключовий” — BM25; якщо запит смисловий/описовий — векторний; для продуктового пошуку — гібрид.

### 8.2 Вплив розміру чанка

Занадто малі чанки (10–15 слів) втрачають контекст, росте шум.  
Занадто великі (500+) змішують теми і “розмивають” embedding.  
Оптимум залежить від задачі, але на практиці часто працює діапазон ~80–180 слів + overlap.

### 8.3 Невідповідна метрика (L2 при нормалізованих векторах)

Для одиничних векторів:

`||a-b||^2 = ||a||^2 + ||b||^2 - 2(a·b) = 2 - 2cos(a,b)`.

Тобто мінімізація L2 еквівалентна максимізації cosine. Якщо вектори нормалізовані — суттєвого конфлікту немає. Якщо ні — ранжування може спотворитися.

### 8.4 Обмеження Pinecone Starter і масштаб 10M

Starter обмежений за кількістю індексів/векторів/ресурсів. Для 10M:

- шардінг по категоріях/роках;
- квантізація, компресія;
- батчевий ingestion пайплайн;
- multi-index або перехід на production-план;
- cold/hot storage і двоступеневий retrieval (cheap pre-filter + ANN rerank).

---

## 9) Вивід скриптів

> Сюди встав результати виконання кожного скрипту або скріншоти терміналу.

### 01_prepare_data.py

```
Читаємо датасет: 10000it [00:06, 1655.30it/s]

Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками (останні 10):
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay ofa Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

### 02_embed.py

```
[16:30:00] Старт 02_embed.py
[16:30:00] Імпорт numpy і pandas...
[16:30:14] Імпорт sentence_transformers (завантажує torch — на WSL+/mnt/d це 2–5 хв, зачекайте)...
[16:31:55] Залежності завантажено за 100.4 с
[16:31:55] Читаємо data/arxiv_subset.parquet...
[16:31:57] Підготовлено текстів: 10000
[16:31:57] Завантаження моделі allenai/specter2_base...
[16:32:45] Модель готова за 47.5 с
[16:32:45] Ембеддинг: 10000 текстів, batch=64, ~157 батчів (CPU: 30–90 хв)
Batches: 100%|████████████████████████████████████████████████████| 157/157 [1:04:45<00:00, 24.75s/it]
[17:37:32] Ембеддинг завершено за 64.8 хв
[17:37:32] Зберігаємо embeddings/embeddings.npy...
[17:37:32] Кількість текстів: 10000
[17:37:32] Форма ембеддингів: (10000, 768)
[17:37:32] Розмірність: 768
[17:37:32] Норма першого вектора: 1.000000
[17:37:32] Готово: embeddings/embeddings.npy
```

### 03_load_to_pinecone.py

```
Upsert у Pinecone: 100%|██████████████████████████████████████████████████████████████| 50/50 [02:33<00:00,  3.06s/it]
Завантаження завершено. Векторів в індексі: 10000
```

### 04_search.py

```
=== Семантичний пошук ===
Query: teaching machines to recognize objects in pictures
1. Capturing knots in polymers | cond-mat.soft | 2007.0 | score=0.8288
2. Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007.0 | score=0.8263
3. The Mathematics | math.HO | 2007.0 | score=0.8256
4. Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007.0 | score=0.8170
5. Why should anyone care about computing with anyons? | quant-ph | 2007.0 | score=0.8146

=== Пошук з фільтром: cs.LG за останні 5 років ===
Query: reinforcement learning
(результатів немає — у підмножині всі статті з 2007 року, фільтр year >= 2020 нічого не знаходить)

=== Пошук з фільтром: до 2015 року ===
Query: reinforcement learning
1. Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa | cs.MA | 2007.0 | score=0.8445
2. Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007.0 | score=0.8194
3. Architecture for Pseudo Acausal Evolvable Embedded Systems | cs.NE | 2007.0 | score=0.8102
4. Why only few are so successful ? | physics.pop-ph | 2007.0 | score=0.8010
5. Opinion Dynamics and Sociophysics | physics.soc-ph | 2007.0 | score=0.7993

=== Local metric: cosine ===
1. Capturing knots in polymers | cond-mat.soft | 2007 | score=0.8294
2. Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007 | score=0.8260
3. The Mathematics | math.HO | 2007 | score=0.8254
4. Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007 | score=0.8181
5. Python for Education: Computational Methods for Nonlinear Systems | nlin.CD | 2007 | score=0.8142

=== Local metric: dot ===
(топ-5 ідентичний cosine — ембеддинги нормалізовані)

=== Local metric: l2 ===
1. Capturing knots in polymers | cond-mat.soft | 2007 | dist=0.5842
2. Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007 | dist=0.5899
3. The Mathematics | math.HO | 2007 | dist=0.5910
4. Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007 | dist=0.6032
5. Python for Education: Computational Methods for Nonlinear Systems | nlin.CD | 2007 | dist=0.6095
```

### 05_chunking.py

```
Fixed chunks: 117
Semantic chunks: 90
Upsert arxiv-chunks-fixed: 100%|████████████████████████████████████████████████████████| 1/1 [00:06<00:00,  6.00s/it]
Upsert arxiv-chunks-semantic: 100%|█████████████████████████████████████████████████████| 1/1 [00:05<00:00,  5.74s/it]

=== Пошук в arxiv-chunks-fixed ===
Query: graph neural networks for chemistry
1. Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is | chunk#3.0 | score=0.8173
2. The Gemini Deep Planet Survey -- GDPS | chunk#3.0 | score=0.8166
3. Lyman Break Galaxies at z~1 and the evolution of the dust attenuation... | chunk#3.0 | score=0.8059
4. The VVDS type-1 AGN sample: The faint end of the luminosity function | chunk#3.0 | score=0.8022
5. Evolution of Magnetic Fields in Stars Across the Upper Main Sequence... | chunk#3.0 | score=0.7961

Query: black hole thermodynamics
1. The VVDS type-1 AGN sample... | chunk#3.0 | score=0.8441
2. Evolution of Magnetic Fields in Stars... | chunk#3.0 | score=0.8279
3. Geochemistry of U and Th... | chunk#3.0 | score=0.8243
4. Our Peculiar Motion Away from the Local Void | chunk#3.0 | score=0.8208
5. The Color Magnitude Distribution of Field Galaxies to z~3... | chunk#3.0 | score=0.8182

Query: transformers for language understanding
1. Our Peculiar Motion Away from the Local Void | chunk#3.0 | score=0.8057
2. The VVDS type-1 AGN sample... | chunk#3.0 | score=0.7983
3. The Spitzer c2d Survey of Weak-line T Tauri Stars II... | chunk#3.0 | score=0.7856
4. A model for the Globular Cluster extreme anomalies | chunk#3.0 | score=0.7852
5. The Gemini Deep Planet Survey -- GDPS | chunk#3.0 | score=0.7842

=== Пошук в arxiv-chunks-semantic ===
Query: graph neural networks for chemistry
1. Geochemistry of U and Th... | chunk#2.0 | score=0.7805
2. (Co)cyclic (co)homology of bialgebroids... | chunk#2.0 | score=0.7732
3. CIV 1549 as an Eigenvector 1 Parameter for AGN | chunk#2.0 | score=0.7597
4. Probing Inward Motions in Starless Cores... | chunk#0.0 | score=0.7530
5. Conjectures on exact solution of 3D orthorhombic Ising... | chunk#2.0 | score=0.7488

Query: black hole thermodynamics
1. New flaring of an ultraluminous X-ray source in NGC 1365 | chunk#2.0 | score=0.7891
2. CIV 1549 as an Eigenvector 1 Parameter for AGN | chunk#2.0 | score=0.7851
3. (Co)cyclic (co)homology of bialgebroids... | chunk#2.0 | score=0.7780
4. Geochemistry of U and Th... | chunk#2.0 | score=0.7778
5. Dark matter in the Milky Way, II... | chunk#0.0 | score=0.7712

Query: transformers for language understanding
1. (Co)cyclic (co)homology of bialgebroids... | chunk#2.0 | score=0.7476
2. Geochemistry of U and Th... | chunk#2.0 | score=0.7415
3. CIV 1549 as an Eigenvector 1 Parameter for AGN | chunk#2.0 | score=0.7060
4. Conjectures on exact solution of 3D orthorhombic Ising... | chunk#2.0 | score=0.6961
5. Evolution of Magnetic Fields in Stars... | chunk#2.0 | score=0.6905
```

### 06_hybrid_search.py

```
######## Query: BERT fine-tuning ########

=== BM25 ===
1. A New Measure of Fine Tuning | hep-ph | 2007 | score=19.1485
2. The NMSSM Solution to the Fine-Tuning Problem... | hep-ph | 2007 | score=17.5338
3. Fine-Tuning in Brane-antibrane Inflation | hep-th | 2007 | score=16.7417
4. Natural SUSY Dark Matter: A Window on the GUT Scale | hep-ph | 2007 | score=13.4309
5. Conformal dynamics in gauge theories via non-perturbative renormalization group | hep-ph | 2007 | score=12.4601

=== Vector (Pinecone) ===
1. Misere quotients for impartial games: Supplementary material | math.CO | 2007 | score=0.8645
2. Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007 | score=0.8533
3. Abstract Convexity and Cone-Vexing Abstractions | math.FA | 2007 | score=0.8500
4. The Compositions of the Differential Operations and Gateaux Directional Derivative | math.CO | 2007 | score=0.8481
5. Experimental local realism tests without fair sampling assumption | quant-ph | 2007 | score=0.8473

=== Hybrid RRF ===
1. A New Measure of Fine Tuning | hep-ph | 2007 | score=0.0164
2. Misere quotients for impartial games: Supplementary material | math.CO | 2007 | score=0.0164
3. The NMSSM Solution to the Fine-Tuning Problem... | hep-ph | 2007 | score=0.0161
4. Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007 | score=0.0161
5. Fine-Tuning in Brane-antibrane Inflation | hep-th | 2007 | score=0.0159

######## Query: Yann LeCun convolutional networks ########

=== BM25 ===
1. On Punctured Pragmatic Space-Time Codes in Block Fading Channel | cs.IT | 2007 | score=13.5079
2. Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary Codes | cs.IT | 2007 | score=13.1797
3. Response of degree-correlated scale-free networks to stimuli | cond-mat.dis-nn | 2007 | score=8.1042
4. Optimization in Gradient Networks | cond-mat.stat-mech | 2007 | score=7.9658
5. Simulation of Robustness against Lesions of Cortical Networks | q-bio.NC | 2007 | score=7.7701

=== Vector (Pinecone) ===
1. Multilayer Perceptron with Functional Inputs: an Inverse Regression Approach | math.ST | 2007 | score=0.8479
2. The Netsukuku network topology | cs.NI | 2007 | score=0.8431
3. The Compositions of the Differential Operations and Gateaux Directional Derivative | math.CO | 2007 | score=0.8429
4. Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007 | score=0.8346
5. Adaptive classification of temporal signals in fixed-weights recurrent neural networks | math.OC | 2007 | score=0.8314

=== Hybrid RRF ===
1. Optimization in Gradient Networks | cond-mat.stat-mech | 2007 | score=0.0308
2. On Punctured Pragmatic Space-Time Codes in Block Fading Channel | cs.IT | 2007 | score=0.0164
3. Multilayer Perceptron with Functional Inputs: an Inverse Regression Approach | math.ST | 2007 | score=0.0164
4. Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary Codes | cs.IT | 2007 | score=0.0161
5. The Netsukuku network topology | cs.NI | 2007 | score=0.0161

######## Query: making computers understand human emotions from text ########

=== BM25 ===
1. On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | score=21.8804
2. An Automated Evaluation Metric for Chinese Text Entry | cs.HC | 2007 | score=17.0865
3. Towards Understanding the Origin of Genetic Languages | q-bio.GN | 2007 | score=16.7227
4. Detecting anchoring in financial markets | q-fin.TR | 2007 | score=12.1845
5. Maximal C*-algebras of quotients and injective envelopes of C*-algebras | math.OA | 2007 | score=11.8844

=== Vector (Pinecone) ===
1. Opinion Dynamics and Sociophysics | physics.soc-ph | 2007 | score=0.8287
2. On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | score=0.8228
3. Extracting the hierarchical organization of complex systems | physics.soc-ph | 2007 | score=0.8092
4. Novelty and Collective Attention | cs.CY | 2007 | score=0.8028
5. Narratives within immersive technologies | cs.HC | 2007 | score=0.8021

=== Hybrid RRF ===
1. On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | score=0.0325
2. Opinion Dynamics and Sociophysics | physics.soc-ph | 2007 | score=0.0164
3. An Automated Evaluation Metric for Chinese Text Entry | cs.HC | 2007 | score=0.0161
4. Towards Understanding the Origin of Genetic Languages | q-bio.GN | 2007 | score=0.0159
5. Extracting the hierarchical organization of complex systems | physics.soc-ph | 2007 | score=0.0159
```

---

## 10) Порівняльна таблиця (Частина 5)

| Запит                                                | BM25 топ-1 | Vector топ-1 | Hybrid (RRF) топ-1 | Коментар |
| ---------------------------------------------------- | ---------- | ------------ | ------------------ | -------- |
| BERT fine-tuning | A New Measure of Fine Tuning (hep-ph) | Misere quotients for impartial games (math.CO) | A New Measure of Fine Tuning (hep-ph) | BM25 знаходить «fine-tuning» буквально; векторний плутає з іншими темами; гібрид зберігає BM25-топ і додає векторні кандидати |
| Yann LeCun convolutional networks | On Punctured Pragmatic Space-Time Codes (cs.IT) | Multilayer Perceptron with Functional Inputs (math.ST) | Optimization in Gradient Networks (cond-mat.stat-mech) | LeCun у корпусі відсутній; BM25 ловить «networks», векторний — нейромережі; RRF піднімає документ, присутній в обох списках |
| making computers understand human emotions from text | On the Development of Text Input Method (cs.CL) | Opinion Dynamics and Sociophysics (physics.soc-ph) | On the Development of Text Input Method (cs.CL) | Перефразований запит: BM25 і гібрид знаходять cs.CL про текст; векторний тягне до соціофізики як семантичної близькості |
