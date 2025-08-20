import onnxruntime
import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- Config ----------------
NSFW_THRESHOLD = 0.2
HENTAI_THRESHOLD = 0.5
TEXT_THRESHOLD_EN = 0.3    # threshold English
TEXT_THRESHOLD_TH = 0.6       # threshold Thai

# ---------------- Load ONNX Image Models ----------------
providers = ["CPUExecutionProvider"]
if onnxruntime.get_device() == "GPU":
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

nsfw_session = onnxruntime.InferenceSession("open-nsfw.onnx", providers=providers)
hentai_session = onnxruntime.InferenceSession("newnsfw.onnx", providers=providers)

# ---------------- Load English Text Model ----------------
tokenizer_en = AutoTokenizer.from_pretrained("unitary/toxic-bert")
model_en = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
model_en.eval()

# ---------------- Load Thai Text Model ----------------
tokenizer_th = AutoTokenizer.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
model_th = AutoModelForSequenceClassification.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
model_th.eval()

# ---------------- Thai dictionary for hybrid approach ----------------
TOXIC_WORDS_TH = [
    # คำด่า/คำหยาบทั่วไป
    "เหี้ย","สัส","ห่า","ชั่ว","อี","ไอ้","กู","มึง","แม่ง","โง่","บ้า",
    "คนโง่","สาด","ด่า","สัสโครต","ไอ้เหี้ย","ไอ้สัส","ไอ้ห่า","ไอ้ชั่ว",
    "ไอ้บ้า","บ้าโง่","เวร","เวรเอ๊ย","เวรกรรม","ไอ้เวร","เวรโว้ย","อีเหี้ย",
    "อีสัส","อีห่า","อีชั่ว","อีบ้า","สัสเวร","ชั่วสัส","ไอ้เหี้ยโว้ย","บ้าโว้ย",

    # คำเกี่ยวกับเพศ
    "ควย","เย็ด","เย็ดหี","เย็ดแม่ง","เย็ดมึง","เอากัน","สวิงกิ้ง","โม๊ค",
    "อมควย","หี","ตูด","หัวนม","อม","เจี๊ยน","เสียว","ปี้","เงี่ยน","เสียวหี",
    "เย็ดตูด","อวัยวะเพศ","อุบาทว์","เอากันเถอะ","เมาแล้วเย็ด","เย็ดทุกวัน",

    # คำด่าเพศหญิง/ชาย
    "ดอกทอง","โสเภณี","นังดอกทอง","ไอ้ดอกทอง","นังเหี้ย","เมียชั่ว",
    "เมียนรก","ผัวชั่ว","สามีชั่ว","ไอ้เมียชั่ว","ไอ้ผัวชั่ว","นังบ้า",
    "แม่โสเภณี","พ่อโสเภณี","ไอ้แม่ง","ไอ้บ้าโสเภณี","เมียห่า","เมียหมา",
    "ผัวเหี้ย","สามีเหี้ย","นังเหี้ยโว้ย",

    # คำเสียดสี/คำสบประมาท
    "ขี้ขลาด","ขี้แพ้","ขี้ขี้","ขี้เลอะเทอะ","ขี้โกง","ขี้โม้","ขี้ตู่",
    "ขี้เกียจ","ขี้แย","ขี้หวง","ขี้อิจฉา","ขี้แพ้ทาง","ขี้แพ้ใจ","ขี้ตระหนี่",
    "ขี้อาย","ขี้เกรงใจ","ขี้อ้อน","ขี้งก","ขี้บ่น","ขี้เสือก","ขี้เมา","ขี้เหล้า",

    # คำอื่นๆ ที่ใช้ด่า/สบประมาท
    "หมา","หมาโง่","หมาบ้า","หมาตาย","หมาเห่า","หมาหัวเน่า","หมาแก่","หมาหลง",
    "สุนัข","สุนัขเห่า","สุนัขบ้า","ไอ้สุนัข","ควาย","ไอ้ควาย","ควายโง่",
    "ควายบ้า","ไอ้ควายโง่","ไอ้ควายบ้า","หมาหมา","หมาห่วย","หมาหยาบ","หมาโว้ย",
    "หมาเหี้ย","หมาเอ๊ย","ไอ้หมาโง่","ไอ้หมาเหี้ย","หมาโง่เหี้ย","หมาเหี้ยโว้ย",

    # คำเสื่อม/คำสกปรกทั่วไป
    "ขี้","เยี่ยว","อ้วก","ขี้ปาก","อุจจาระ","อุบาทว์","ส้วม","ห้องน้ำสกปรก",
    "ขี้หมา","ขี้ควาย","อ้วกหมา","น้ำเหลือง","น้ำหนอง","น้ำลาย","น้ำคาวปลา",
    "กาก","ขี้กาก","เศษ","ขยะ","ขี้ข้า","ขี้หมาเหี้ย","ขี้หมาโว้ย","ของเสีย",
    "ตอ","ซาก","ซากศพ","ซากหมา","ซากควาย","ตอควาย","เศษขยะ","กากขยะ",

    # คำ slang ยอดนิยมใน social
    "เงี่ยน","หื่น","หีบาน","หีโหนก","หีใหญ่","หีเล็ก","ควยใหญ่","ควยเล็ก",
    "ตูดใหญ่","ตูดเล็ก","เสียวมาก","เสียวสุดๆ","เย็ดแรง","เย็ดโว้ย","โม๊กควย",
    "อมหี","ล่อ","เอาเข้า","แตกใน","แตกใส่","เย็ดมัน","เย็ดตูด","เย็ดหีโว้ย",

    # คำ slang ด่าอื่นๆ
    "ไอ้เหี้ยโว้ย","อีเหี้ยโว้ย","บ้าเหี้ย","สัสเหี้ย","เหี้ยบ้า","สัสบ้า",
    "เหี้ยสัส","ไอ้สัสโว้ย","อีสัสโว้ย","เหี้ยสัสโว้ย","ไอ้ห่าโว้ย","อีห่าโว้ย",
    "ห่าโว้ย","สัสโว้ย","สัสห่า","สัสเหี้ยโว้ย","เหี้ยห่า","อีห่าเหี้ย","ห่าเหี้ย",
    "ไอ้เหี้ยห่า","อีเหี้ยห่า","ไอ้สัสห่า","อีสัสห่า","สัสเหี้ยห่า","เหี้ยสัสห่า"
]

# ---------------- Image Helper ----------------
def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB').resize((224, 224))
    img = np.array(img).astype(np.float32)
    img = (img / 255.0 - 0.5) / 0.5
    img = np.expand_dims(img, axis=0)
    return img

def infer_model(session, image_path, threshold=0.5):
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    img_input = preprocess_image(image_path)
    outputs = session.run([output_name], {input_name: img_input})
    score = float(outputs[0][0][1])
    return score, score > threshold

def classify_image(image_path, nsfw_threshold=NSFW_THRESHOLD, hentai_threshold=HENTAI_THRESHOLD):
    nsfw_score, is_nsfw = infer_model(nsfw_session, image_path, threshold=nsfw_threshold)
    if not is_nsfw:
        return "Safe", nsfw_score, None
    hentai_score, is_hentai = infer_model(hentai_session, image_path, threshold=hentai_threshold)
    if is_hentai:
        return "Hentai", nsfw_score, hentai_score
    else:
        return "Porn", nsfw_score, hentai_score

# ---------------- Text Helpers ----------------
def classify_text_en(text, threshold=TEXT_THRESHOLD_EN):
    inputs = tokenizer_en(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model_en(**inputs)
        probs = torch.sigmoid(outputs.logits)[0].cpu().numpy()
    labels = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]
    scores = {label: float(score) for label, score in zip(labels, probs)}
    is_toxic = any(score > threshold for score in probs)
    return {"scores": scores, "is_toxic": is_toxic}

def classify_text_th(text, threshold=TEXT_THRESHOLD_TH):
    # โมเดลตรวจ
    inputs = tokenizer_th(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model_th(**inputs)
        probs = torch.sigmoid(outputs.logits)[0].cpu().numpy()
    model_score = float(probs[0])  # สมมติ label toxic index 0

    # dictionary ตรวจ
    text_lower = text.lower()
    is_dict_toxic = any(word in text_lower for word in TOXIC_WORDS_TH)

    is_toxic = model_score > threshold or is_dict_toxic
    return {"scores": {"toxic": model_score}, "is_toxic": is_toxic}

# ---------------- Main ----------------
if __name__ == "__main__":
    image_path = "06-8.jpg"
    text_en = "f*ck you idiot"
    text_th = "ผมอีบ้า"

    # ตรวจสอบภาพ
    category, nsfw_score, hentai_score = classify_image(image_path)
    print("----- Image Result -----")
    print(f"Image Category: {category}")
    print(f"NSFW Score: {nsfw_score:.3f}")
    if hentai_score is not None:
        print(f"Hentai Score: {hentai_score:.3f}")

    # ตรวจสอบข้อความอังกฤษ
    result_en = classify_text_en(text_en)
    print("\n----- English Text Result -----")
    print(f"Text: {text_en}")
    for label, score in result_en["scores"].items():
        print(f"{label.capitalize()} Score: {score:.3f}")
    print(f"Is Toxic/Profanity: {result_en['is_toxic']}")

    # ตรวจสอบข้อความไทย
    result_th = classify_text_th(text_th)
    print("\n----- Thai Text Result -----")
    print(f"ข้อความ: {text_th}")
    for label, score in result_th["scores"].items():
        print(f"{label.capitalize()} Score: {score:.3f}")
    print(f"Is Toxic/Profanity: {result_th['is_toxic']}")
