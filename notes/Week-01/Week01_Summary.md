# Week 01 — Introduction to Data Science and Data Analyst Tools

> **วิชา:** 1312414 Data Science · **ผู้สอน:** Satida Sookpong · **ที่มา:** `docs/Week-01/Week01_Lecture.pptx.pdf` (39 สไลด์) · **ตำรา:** Ozdemir (2024) บทที่ 1–3, McKinney (2022) บทที่ 1–5

## TL;DR
- **Data science** คือ *กระบวนการ* หาความรู้จากข้อมูล ไม่ใช่เครื่องมือหรือโปรแกรมใดโปรแกรมหนึ่ง ผลลัพธ์คือความรู้ที่นำไปตัดสินใจได้
- ต้องมี 3 ด้าน: **Math/Statistics + Programming + Domain knowledge** (Venn diagram ของ Conway)
- กระบวนการ 5 ขั้น: **Ask → Obtain → Explore → Model → Communicate** เริ่มจาก *คำถาม* ไม่ใช่จากข้อมูล
- ระดับการวัดข้อมูล 4 ระดับ: **Nominal → Ordinal → Interval → Ratio** ระดับที่สูงกว่าคำนวณได้มากกว่า
- Python: `import numpy as np`, `import pandas as pd`; NumPy เร็วเพราะ vectorization; slice ของ NumPy เป็น **view** ไม่ใช่ copy

## 1. แนวคิดหลัก

### 1.1 What is Data Science? (Part 1)
- ข้อมูลมีทุกที่ IDC คาดว่าข้อมูลโลกจะมีประมาณ **175 zettabytes ในปี 2025** มาจาก POS, แอป, เซนเซอร์, social media และ log ของระบบ
- ปัญหาไม่ใช่ข้อมูลน้อย แต่คือ**ข้อมูลมากจนคนอ่านไม่ทัน** องค์กรจึงต้องการคนที่เปลี่ยนข้อมูลเป็นการตัดสินใจได้
- นิยาม (Ozdemir): *"the process of acquiring knowledge through data"*
- ความรู้จากข้อมูลใช้ทำอะไรได้บ้าง:
  - **Make informed decisions** เช่น เลือกทำเลเปิดสาขา
  - **Predict the future** เช่น คาดการณ์ยอดขาย
  - **Understand the past/present** เช่น หาสาเหตุที่ยอดขายลดลง
  - **Create new products** เช่น ระบบแนะนำสินค้า
- ข้อมูลจริงยุ่งเหยิง (messy) มีค่าผิด ค่าหาย หน่วยไม่ตรงกัน **งานส่วนใหญ่ของ analyst คือทำให้ข้อมูลพร้อมใช้**
- **Venn diagram** (Conway, 2010)
  - Math + Programming แต่ไม่มี Domain = ML ที่ไม่รู้ว่ากำลังแก้ปัญหาอะไร
  - Programming + Domain แต่ไม่มีสถิติ = **Danger zone**
  - **Math**: สร้างและประเมินโมเดล บอกได้ว่าผลน่าเชื่อถือแค่ไหน (uncertainty) วิชานี้ใช้สถิติเชิงพรรณนา สถิติเชิงอนุมาน และ linear algebra เบื้องต้น
  - **Programming**: จัดการข้อมูลที่ใหญ่เกินทำด้วยมือ ทำให้งาน reproducible วิชานี้ใช้ Python เป็นหลัก และ SQL สำหรับฐานข้อมูล
  - **Domain**: รู้ว่าตัวเลขแต่ละตัวหมายถึงอะไร เช่น ยอดขายพุ่งในเดือนกุมภาพันธ์อาจเป็นเพราะวาเลนไทน์ ไม่ใช่ความผิดพลาด
- วิชานี้เน้นทักษะของ **Data Analyst** และแตะพื้นฐานของ Data Scientist (ตำราบอกว่าความต่างระหว่าง data science กับ analytics ยังถกเถียงกันอยู่)

### 1.2 The Data Science Process (Part 2)
- **5 ขั้นตอนตาม Ozdemir บทที่ 3** (สไลด์ 16–20)
  1. **Ask an interesting question**: ระดมคำถามก่อนโดยยังไม่สนว่ามีข้อมูลไหม แล้วทำให้แคบ เฉพาะเจาะจง และวัดได้ ถามตัวเองว่า *"ถ้าได้คำตอบ จะเปลี่ยนการตัดสินใจอะไร"*
  2. **Obtain the data**: แหล่งข้อมูลมีทั้งฐานข้อมูลองค์กร ไฟล์ API เว็บไซต์ และแบบสำรวจ ตรวจคุณภาพ ความครบถ้วน และ bias ตั้งแต่ต้น และคำนึงถึงจริยธรรมกับ **PDPA**
  3. **Explore the data**: ดูโครงสร้างและชนิด/ระดับของแต่ละคอลัมน์ สรุปด้วยสถิติเชิงพรรณนาและกราฟ หาค่าหาย ค่าผิดปกติ และความสัมพันธ์ ผลที่ได้คือเข้าใจข้อมูลมากขึ้นและมีสมมติฐานใหม่
  4. **Model the data**: ใช้สถิติหรือ ML ตอบคำถาม (regression ทำนายยอดขาย, clustering แบ่งกลุ่มลูกค้า) ต้องวัดผลและ**เทียบกับ baseline** โมเดลที่ซับซ้อนที่สุดไม่ใช่โมเดลที่ดีที่สุดเสมอไป
  5. **Communicate and visualize**: *"ผลวิเคราะห์ที่ไม่มีใครเข้าใจ = ไม่มีประโยชน์"* เลือกกราฟให้ตรงคำถาม ตั้งชื่อกราฟเป็นข้อสรุป บอกข้อจำกัดตรงๆ **ขั้นนี้อาจสำคัญที่สุด**
- สไลด์ 15 แสดงอีกแบบ (อิง **CRISP-DM**, Cross Industry Standard Process for Data Mining) แยกเป็น 6 กล่อง: Business/Problem Definition → Data Acquisition → Data Preparation → EDA → Modelling → Communication/Deployment

### 1.3 Types and Levels of Data (Part 3)
- **Structured**: มองเป็น observations (แถว) × characteristics (คอลัมน์) เก็บในสเปรดชีตหรือ relational database ได้
- **Semi-structured** เช่น **JSON**: มี key ชัดเจนแต่ซ้อนกันหลายชั้น (1 ออเดอร์มีหลายสินค้า) ต้องแปลงเป็นตารางก่อนวิเคราะห์
- **Unstructured**: รูปภาพ ข้อความ วิดีโอ ประเมินว่าข้อมูลโลก **80–90%** เป็นแบบนี้
- **Quantitative vs Qualitative**: ใช้คำถามว่า *"เอาค่ามาบวกกันแล้วมีความหมายไหม"* ถ้ามีความหมายคือ quantitative
- **Discrete (นับ) vs Continuous (วัด)**
- **4 levels of measurement** (Stevens, 1946): ระดับบนทำได้ทุกอย่างที่ระดับล่างทำได้

## 2. คำศัพท์และนิยาม

| คำศัพท์ | ความหมาย | ตัวอย่าง |
|---|---|---|
| Data science | กระบวนการหาความรู้จากข้อมูล | — |
| Structured data | ข้อมูลในรูปตาราง แถว × คอลัมน์ | Excel, SQL table |
| Semi-structured data | มี key/tag แต่โครงสร้างไม่ตายตัว ซ้อนกันได้ | JSON |
| Unstructured data | ไม่มีโครงสร้างมาตรฐาน | รูป, ข้อความ, วิดีโอ |
| Quantitative | วัดเป็นตัวเลขและคำนวณได้มีความหมาย | ยอดขาย, น้ำหนัก |
| Qualitative | หมวดหมู่หรือคำอธิบาย | สาขา, รหัสไปรษณีย์ |
| Discrete | ค่าที่นับได้ มีเฉพาะบางค่า | จำนวนลูกค้า, แต้มลูกเต๋า |
| Continuous | ค่าต่อเนื่องที่วัดได้ | ส่วนสูง, เวลา, อุณหภูมิ |
| EDA | Exploratory Data Analysis: สำรวจและสรุปข้อมูลก่อนสร้างโมเดล | `df.describe()` |
| CRISP-DM | กระบวนการมาตรฐานสำหรับงาน data mining | — |
| Vectorization | คำนวณทั้ง array ในคำสั่งเดียว ไม่ต้องเขียน loop | `data * 10` |
| View | slice ที่ชี้ไปยังข้อมูลเดิม ไม่ได้คัดลอก | `arr[5:8]` |

## 3. ตารางเปรียบเทียบ

### ระดับการวัดข้อมูล 4 ระดับ
| ระดับ | ลักษณะ | การดำเนินการที่ทำได้ | ค่ากลางที่ใช้ได้ | ตัวอย่าง |
|---|---|---|---|---|
| **Nominal** | ชื่อ/หมวดหมู่ ไม่มีลำดับ | `=`, `≠`, นับจำนวน | mode | กรุ๊ปเลือด, สัญชาติ, สาขา |
| **Ordinal** | มีลำดับ แต่ระยะห่างไม่มีความหมาย | เรียงลำดับ, `<`, `>` | median, mode | Likert 1–5, bronze < silver < gold |
| **Interval** | ผลต่างมีความหมาย **ไม่มีศูนย์แท้** | `+`, `−` (คูณ/หารไม่มีความหมาย) | mean, median, SD | อุณหภูมิ °C |
| **Ratio** | **มีศูนย์แท้** (0 = ไม่มีเลย) | `×`, `÷`, เทียบเป็นสัดส่วน | mean, median, geometric mean | เงิน, น้ำหนัก, Kelvin |

### คำถามกว้าง vs คำถามเฉพาะเจาะจง
| กว้างเกินไป ✗ | เฉพาะเจาะจง ✓ |
|---|---|
| ทำอย่างไรให้ร้านขายดีขึ้น | เมนูใดขายได้มากที่สุดช่วง 7–9 โมงเช้าในไตรมาสที่ผ่านมา |
| ลูกค้าชอบอะไร | ลูกค้าที่กลับมาซื้อภายใน 30 วันมีกี่ % แยกตามสาขา |

### Python: ข้อดีและข้อจำกัด
| ข้อดี | ข้อจำกัด |
|---|---|
| อ่านง่าย เขียนง่าย | เป็นภาษา interpreted จึงช้ากว่า Java/C++ |
| library ครบ ชุมชนใหญ่ | **GIL** ทำให้ multithreading งานที่ใช้ CPU หนักทำได้ยาก |
| เป็น glue language เชื่อมโค้ด C/C++/Fortran | ไม่เหมาะกับระบบที่ต้องตอบสนองเร็วมาก เช่น HFT |
| ใช้ได้ทั้งงานวิจัยและระบบจริง (แก้ two-language problem) | ทางแก้: NumPy (เขียนด้วย C) หรือ Numba |

## 4. โค้ดที่ต้องจำ

```python
# Import conventions (ห้ามใช้ from numpy import * เพราะชื่อจะชนกับ built-in เช่น min, max)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels as sm

pd.options.display.max_rows = 20
np.set_printoptions(precision=4, suppress=True)
```

```python
# NumPy ndarray
data = np.array([[1.5, -0.1, 3],
                 [0,   -3,  6.5]])
data.shape           # (2, 3)  ขนาด
data.dtype           # float64 ชนิดข้อมูล
data * 10            # vectorization: คูณทุกช่อง ไม่ต้องใช้ loop
data[data < 0] = 0   # boolean indexing: เลือกตามเงื่อนไข
data.mean(axis=0)    # axis=0 คำนวณลงตามแถว ได้ค่าเฉลี่ยของแต่ละคอลัมน์
```

```python
# View vs Copy
arr = np.arange(10)
s = arr[5:8]          # slice = view
s[:] = 99             # arr เปลี่ยนด้วย -> [0 1 2 3 4 99 99 99 8 9]
safe = arr[5:8].copy()
safe[:] = 0           # arr ไม่เปลี่ยน
```

```python
# pandas preview (สัปดาห์ 2 จะเรียนละเอียด)
df = pd.DataFrame({"item": ["Latte", "Mocha", "Tea"],
                   "price": [85, 95, 65],
                   "sold":  [420, 260, 300]})
df["revenue"] = df["price"] * df["sold"]   # คำนวณทั้งคอลัมน์
df.describe()                              # สถิติเชิงพรรณนา
df["item"].value_counts()                  # นับความถี่
df[df["price"] > 80]                       # กรองแถว
```
- DataFrame = ตาราง 2 มิติที่มี label โดยแต่ละคอลัมน์คือ **Series**

## 5. จุดที่มักสับสนและข้อควรระวัง
- **ตัวเลขไม่ได้แปลว่าเป็น quantitative เสมอไป**: รหัสไปรษณีย์และเบอร์โทรเป็น qualitative (nominal) เพราะเอามาบวกกันแล้วไม่มีความหมาย
- **Interval กับ Ratio**: 0°C ไม่ได้แปลว่าไม่มีอุณหภูมิ จึงเป็น interval และพูดว่า "20°C ร้อนเป็น 2 เท่าของ 10°C" ไม่ได้ ส่วน Kelvin เป็น ratio
- **Ordinal**: ระยะห่างระหว่าง 1→2 กับ 4→5 ใน Likert ไม่จำเป็นต้องเท่ากัน ค่ากลางที่เหมาะคือ median
- **NumPy slice เป็น view**: แก้ slice แล้ว array เดิมเปลี่ยนด้วย ถ้าต้องการสำเนาให้ใช้ `.copy()`
- **`axis=0`** คำนวณลงตามแถว ผลลัพธ์เป็นค่าต่อคอลัมน์
- **กับดักในกระบวนการ**: เริ่มจากข้อมูลแทนคำถาม, ข้าม EDA แล้วรีบสร้างโมเดล, ไม่ตรวจคุณภาพข้อมูล, สรุปเกินหลักฐาน (**correlation ≠ causation**)
- สไลด์ 15 ตั้งชื่อว่า "Five Steps" แต่แสดง 6 กล่องตามแนว CRISP-DM ถ้าข้อสอบถาม 5 ขั้นของ Ozdemir ให้ตอบ Ask, Obtain, Explore, Model, Communicate

## 6. คำถามทบทวน

1. นิยาม data science ตาม Ozdemir คืออะไร และทำไมจึงบอกว่าเป็น "กระบวนการ"
   <details><summary>เฉลย</summary>

   "The process of acquiring knowledge through data" เป็นกระบวนการเพราะไม่ได้ผูกกับเครื่องมือหรือโปรแกรมใด เป้าหมายคือความรู้ที่นำไปตัดสินใจได้
   </details>

2. ถ้ามีทักษะ Programming กับ Domain knowledge แต่ไม่มีสถิติ จะตกอยู่ในส่วนไหนของ Venn diagram และเพราะอะไรจึงอันตราย
   <details><summary>เฉลย</summary>

   Danger zone เพราะทำการวิเคราะห์ได้และดูน่าเชื่อ แต่ประเมินไม่ได้ว่าผลน่าเชื่อถือแค่ไหน
   </details>

3. เรียง 5 ขั้นตอนของ data science ตาม Ozdemir
   <details><summary>เฉลย</summary>

   Ask an interesting question → Obtain the data → Explore the data → Model the data → Communicate and visualize
   </details>

4. จงจัดระดับการวัด: (ก) คะแนนความพึงพอใจ 1–5 (ข) อุณหภูมิ °C (ค) รายได้ต่อเดือน (ง) กรุ๊ปเลือด
   <details><summary>เฉลย</summary>

   (ก) Ordinal (ข) Interval (ค) Ratio (ง) Nominal
   </details>

5. รหัสไปรษณีย์เป็นข้อมูล quantitative หรือ qualitative เพราะอะไร
   <details><summary>เฉลย</summary>

   Qualitative (nominal) เพราะเอามาบวกหรือหาค่าเฉลี่ยแล้วไม่มีความหมาย
   </details>

6. แปลงคำถาม "ลูกค้าชอบอะไร" ให้เป็นคำถามที่ดี
   <details><summary>เฉลย</summary>

   ตัวอย่าง: "ลูกค้าที่กลับมาซื้อภายใน 30 วันมีกี่ % แยกตามสาขา" ต้องแคบ วัดได้ และบอกได้ว่าต้องใช้ข้อมูลอะไร
   </details>

7. หลังรันโค้ดนี้ `arr` มีค่าอะไร: `arr = np.arange(5); s = arr[1:3]; s[:] = 0`
   <details><summary>เฉลย</summary>

   `[0, 0, 0, 3, 4]` เพราะ slice เป็น view
   </details>

8. ทำไม NumPy จึงเร็วกว่า Python list
   <details><summary>เฉลย</summary>

   เก็บข้อมูลในหน่วยความจำต่อเนื่อง อัลกอริทึมเขียนด้วย C จึงไม่ต้องตรวจชนิดทีละตัว และคำนวณทั้ง array ในคำสั่งเดียว (vectorization)
   </details>

## อ้างอิง
- Ozdemir, S. (2024). *Principles of Data Science* (3rd ed.). บทที่ 1–3
- McKinney, W. (2022). *Python for Data Analysis* (3rd ed.). บทที่ 1, 4, 5.1, 6.1
- Conway, D. (2010). *The Data Science Venn Diagram*
- Stevens, S. S. (1946). On the Theory of Scales of Measurement. *Science, 103*(2684)
- Reinsel, Gantz & Rydning (2018). *Data Age 2025*. IDC White Paper
