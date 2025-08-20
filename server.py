import io
import grpc
from concurrent import futures
import onnxruntime
import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import nsfw_pb2
import nsfw_pb2_grpc

# ---------------- Config ----------------
NSFW_THRESHOLD = 0.2
HENTAI_THRESHOLD = 0.5
TEXT_THRESHOLD_EN = 0.3
TEXT_THRESHOLD_TH = 0.6
CROP_SIZE = 224  # ขนาดภาพสำหรับโมเดล

# ---------------- Load ONNX Image Models ----------------
providers = ["CPUExecutionProvider"]
if onnxruntime.get_device() == "GPU":
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

nsfw_session = onnxruntime.InferenceSession("open-nsfw.onnx", providers=providers)
hentai_session = onnxruntime.InferenceSession("newnsfw.onnx", providers=providers)

# ---------------- Load Text Models ----------------
tokenizer_en = AutoTokenizer.from_pretrained("unitary/toxic-bert")
model_en = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
model_en.eval()

tokenizer_th = AutoTokenizer.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
model_th = AutoModelForSequenceClassification.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
model_th.eval()

# ---------------- Thai dictionary ----------------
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

# ---------------- Image Helpers ----------------
def preprocess_image(image_bytes: bytes):
    """Resize whole image to 224x224 and normalize"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((CROP_SIZE, CROP_SIZE))
    img_array = np.array(img).astype(np.float32)
    img_array = (img_array / 255.0 - 0.5) / 0.5  # normalize [-1,1]
    img_array = np.expand_dims(img_array, axis=0)  # add batch dim
    return img_array

def infer_model(session, image_bytes: bytes, threshold=0.5):
    img_input = preprocess_image(image_bytes)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    outputs = session.run([output_name], {input_name: img_input})
    score = float(outputs[0][0][1])  # assume index 1 = NSFW
    return score, score > threshold

def classify_image(image_bytes: bytes):
    nsfw_score, is_nsfw = infer_model(nsfw_session, image_bytes, threshold=NSFW_THRESHOLD)
    if not is_nsfw:
        return "Safe", nsfw_score, None
    hentai_score, is_hentai = infer_model(hentai_session, image_bytes, threshold=HENTAI_THRESHOLD)
    if is_hentai:
        return "Hentai", nsfw_score, hentai_score
    return "Porn", nsfw_score, hentai_score

# ---------------- Text Helpers ----------------
def classify_text_en(text: str, threshold=TEXT_THRESHOLD_EN):
    inputs = tokenizer_en(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model_en(**inputs)
        probs = torch.sigmoid(outputs.logits)[0].cpu().numpy()
    return {"scores": {"toxic_eng": float(probs[0])}, "is_toxic": probs[0] > threshold}

def classify_text_th(text: str, threshold=TEXT_THRESHOLD_TH):
    inputs = tokenizer_th(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model_th(**inputs)
        probs = torch.sigmoid(outputs.logits)[0].cpu().numpy()
    text_lower = text.lower()
    is_dict_toxic = any(word in text_lower for word in TOXIC_WORDS_TH)
    return {"scores": {"toxic_th": float(probs[0])}, "is_toxic": probs[0] > threshold or is_dict_toxic}

# ---------------- Servicer ----------------
class NSFWServicer(nsfw_pb2_grpc.NSFWServiceServicer):
    def CheckNSFW(self, request, context):
        try:
            category, nsfw_score, hentai_score = classify_image(request.image_data)
        except Exception as e:
            context.set_details(f"Invalid image: {str(e)}")
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            return nsfw_pb2.NSFWResponse()
        return nsfw_pb2.NSFWResponse(
            nsfw_score=nsfw_score,
            hentai_score=hentai_score or 0.0,
            is_nsfw=(category != "Safe"),
            category=category
        )

    def CheckTextNSFW(self, request, context):
        text = request.text.strip()
        if not text:
            context.set_details("Text is empty")
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            return nsfw_pb2.TextNSFWResponse()
        result_en = classify_text_en(text)
        result_th = classify_text_th(text)
        is_nsfw = result_en["is_toxic"] or result_th["is_toxic"]
        return nsfw_pb2.TextNSFWResponse(
            nsfw_score=max(result_en["scores"]["toxic_eng"], result_th["scores"]["toxic_th"]),
            is_nsfw=is_nsfw,
            flags=(["toxic_eng"] if result_en["is_toxic"] else []) + (["toxic_th"] if result_th["is_toxic"] else [])
        )

# ---------------- Serve ----------------
def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    nsfw_pb2_grpc.add_NSFWServiceServicer_to_server(NSFWServicer(), server)
    server.add_insecure_port('[::]:3000')
    server.start()
    print("NSFW gRPC server running on port 3000...")
    server.wait_for_termination()

if __name__ == "__main__":
    serve()
