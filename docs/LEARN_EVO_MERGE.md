# คู่มือเจาะลึก: Evo-L2S Multi-Objective Evolutionary Model Merging

คู่มือสรุปงานวิจัย **[Evo-L2S: Multi-objective Evolutionary Merging Enables Efficient Reasoning Models (arXiv:2604.06465)](https://arxiv.org/abs/2604.06465)** และวิธีดัดแปลงให้รันไวในหน่วยความจำบน 1× Colab GPU ครับ

---

## 1. ปัญหา Long-to-Short (L2S) Reasoning
โมเดลสาย reasoning (เช่น `DeepSeek-R1-Distill-Qwen-1.5B`) เก่งคณิตศาสตร์และตรรกะมาก แต่มัก **"คิดยาวเกินจำเป็น"** (overthinking) เสียเวลาและค่า token มหาศาล ส่วนโมเดลสาย instruct (เช่น `Qwen2.5-1.5B-Instruct`) ตอบไวกระชับ แต่มักพลาดโจทย์ซับซ้อน

**Evo-L2S** ถามว่า: *"เราจะผสม 2 โมเดลนี้ใน Weight Space โดยไม่ต้องเทรน gradient เลย เพื่อให้ได้ชุดโมเดลบน **Pareto Front** ที่ทั้งแม่นและคิดสั้นลงได้ไหม?"*

---

## 2. ทำไมจับคู่ 2 ตัวนี้แล้ว merge ติด 100%?
- `Qwen/Qwen2.5-1.5B-Instruct` (*Fast*) และ `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (*Slow*, ต่อยอดจาก `Qwen2.5-Math-1.5B`) ใช้โครงสร้าง `Qwen2ForCausalLM` เหมือนกันเป๊ะ (`28 layers`, `1,536 hidden`, `12Q/2KV`, `151,936 vocab`)
- **กับดักสำคัญ:** Chat template และ EOS token **ต่างกัน!** (`<|im_end|>=151645` vs `<｜end▁of▁sentence｜>=151643`) โค้ดนี้จึง:
  1. รายงาน `fast_native` และ `slow_native` ด้วย template เดิมเป็นเพดานอ้างอิง
  2. เทียบ merge ทุกตัว (`linear`, `slerp`, `ties`, `dare`, `evo_l2s`) บน **unified prompt เดียวกัน** พร้อม **multi-EOS stopping `[151643, 151645]`** เพื่อกันการวนลูปและรักษาความแฟร์ 100%

---

## 3. เปรียบเทียบสูตร Merge ทั้ง 5 แบบใน `src/evo_merge/merge_ops.py`
1. **Linear:** $W = (1-t) W_F + t W_S$
2. **SLERP:** อินเทอร์โพเลตตามส่วนโค้งบนทรงกลม (รักษา norm ได้ดีกว่า Linear; มี fallback เป็น Linear เมื่อ `|dot| > 0.9995` หรือเวกเตอร์เป็นศูนย์)
3. **TIES-Merging:** แปลงเป็น task vector $\tau = W - W_{\text{base}}$ → **Trim** (เก็บ top `density=50%`) → **Elect Sign** (เลือกเครื่องหมายข้างมาก) → **Disjoint Mean** (เฉลี่ยเฉพาะตัวที่เครื่องหมายตรงกัน)
4. **DARE:** สุ่ม drop สมาชิกใน task vector ด้วยอัตรา `p=0.3` แล้วคูณชดเชย $1/(1-p)$
5. **Evo-L2S Layer-Wise Genome:** ใช้ยีน **8 ค่าใน `[0, 1]^8`** (1 ยีนสำหรับ `embed/norm` + 7 ยีนสำหรับ 7 บล็อก × 4 layers) ผสมแต่ละชั้นด้วย `slerp` ด้วยสัดส่วนไม่เท่ากัน — เช่น ให้ชั้นต้นเข้าใจภาษา (Fast) แต่ให้ชั้นกลาง/ลึกใช้เหตุผล (Slow)!

---

## 4. ทำไมต้อง NSGA-II + Entropy-Guided Fitness Subset?
- ถ้าประเมินทุก genome บน GSM8K test เต็ม 1,319 ข้อจะช้ามาก
- **Entropy-Guided Subset:** วัด **first-token predictive entropy** ของโมเดล `slow` บนคลัง `calib_pool_size=120` ข้อ แล้วสุ่มแบบแบ่งชั้น **40 ข้อ** (เน้นข้อไม่แน่นอนสูง: Q4=40%, Q3=30%, Q2=20%, Q1=10%) เพื่อแยกโมเดลเก่งออกจากโมเดลอ่อนได้ไวที่สุด
- **NSGA-II:** ใช้ **Non-Dominated Sorting + Crowding Distance + SBX Crossover + Polynomial Mutation** หาชุดคำตอบที่ไม่มีตัวไหนชนะได้ทุกด้านพร้อมกันบน **`(accuracy ↑, -mean_tokens ↑)`** พร้อมติดตามค่า **2D Pareto Hypervolume** ทุกรุ่น

---

## 5. วิธีอ่านกราฟทั้ง 4 รูป
1. **`pareto_front.png`** — ยิ่งอยู่ **ซ้ายบน** ยิ่งดี (แม่นขึ้น + คิดสั้นลง!): ดูว่าเส้นเขียว `Evo-L2S` ผลักเหนือจุด `linear`/`slerp`/`ties`/`dare` หรือไม่
2. **`layer_weight_genome.png`** — Heatmap สีเหลือง (Slow) vs ม่วง (Fast) ในแต่ละบล็อกชั้น → ดูว่าวิวัฒนาการค้นพบสูตรไหนที่ทำงานได้ดี!
3. **`evolution_hypervolume.png`** — ค่า Hypervolume ที่เพิ่มขึ้นทุก generation บ่งชี้ว่า search กำลังลู่เข้าหา Pareto front ที่ดีขึ้น
4. **`subset_entropy_dist.png`** — ตรวจการกระจายตัวของ subset 40 ข้อที่คัดมา และการเลื่อนไปทางซ้ายของจำนวน token ที่โมเดล `evo_balanced` สร้างจริงเทียบกับ `slow_native`!
