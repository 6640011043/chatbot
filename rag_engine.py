from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from google import genai
import time


def create_vector_db(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index + 1

    print(f"✅ แบ่งข้อมูลเป็น Chunk ทั้งหมด: {len(chunks)} Chunks")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    db = FAISS.from_documents(chunks, embeddings)
    print("✅ สร้าง FAISS Vector Store สำเร็จ")
    return db


def create_gemini(api_key):
    client = genai.Client(
        api_key=api_key.strip()
    )
    return client


def generate_answer(client, prompt):
    retry = 3
    for i in range(retry):
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt
            )
            return response
        except Exception as e:
            print(f"⚠️ Gemini Error ครั้งที่ {i+1}: {e}")
            time.sleep(5)
    return None


def ask_rag(
    db,
    client,
    question,
    top_k=4
):
    greetings = ["สวัสดี", "hello", "hi", "หวัดดี", "สอบถามครับ", "สอบถามค่ะ"]
    if question.strip().lower() in greetings:
        welcome_msg = "สวัสดีครับ! มีข้อสงสัยหรือต้องการสอบถามข้อมูลเกี่ยวกับ กยศ. มหาวิทยาลัยสงขลานครินทร์ เรื่องใด สามารถพิมพ์ถามได้เลยครับ"
        return {
            "answer": welcome_msg,
            "retrieval": []
        }

    # ดึงเอกสารที่เกี่ยวข้อง (k=8 แล้วคัดเลือกไฟล์ละไม่เกิน 2 chunks รวมสูงสุด 4 chunks)
    raw_results = db.similarity_search_with_score(question, k=8)

    selected_docs = []
    file_chunks_count = {}

    for doc, distance in raw_results:
        fn = doc.metadata.get("filename", "unknown")
        if file_chunks_count.get(fn, 0) < 2:
            selected_docs.append((doc, distance))
            file_chunks_count[fn] = file_chunks_count.get(fn, 0) + 1
        if len(selected_docs) >= 4:
            break

    if len(selected_docs) < 4:
        for item in raw_results:
            if item not in selected_docs:
                selected_docs.append(item)
            if len(selected_docs) >= 4:
                break

    context = ""
    retrieval = []

    for rank, (doc, score) in enumerate(selected_docs, 1):
        context += doc.page_content + "\n\n"
        page = doc.metadata.get("page", 0) + 1
        filename = doc.metadata.get("filename", "ไม่ระบุชื่อไฟล์").replace("\\", "/").split("/")[-1]
        similarity = 1 / (1 + score)

        retrieval.append({
            "rank": rank,
            "chunk": doc.metadata.get("chunk_id", "ไม่พบ"),
            "page": page,
            "filename": filename,
            "similarity": similarity
        })

    prompt = f"""ข้อมูลอ้างอิง (Context):
{context}
-------------------------
คำสั่งสำคัญ: 
กรุณาวิเคราะห์ "คำถามของผู้ใช้งาน" ด้านล่างนี้ แล้วตอบตามเงื่อนไขอย่างเคร่งครัด:

1. หากคำถามเป็นเพียงการทักทาย, กล่าวขอบคุณ, หรือพูดคุยเล่นทั่วไป (เช่น สวัสดี, ดีจ้า, ขอบคุณ, ทำอะไรได้บ้าง) 
   -> ให้ตอบกลับแบบเป็นมิตรโดยไม่ต้องสนใจ Context และต้องพิมพ์คำว่า [GENERAL] ไว้หน้าสุดของคำตอบเสมอ

2. หากคำถามต้องการข้อมูล กยศ. 
   -> ให้ตอบโดยใช้เนื้อหาจาก Context เท่านั้น ห้ามคิดเอง 
   -> หากไม่มีเนื้อหาใน Context ที่ตอบคำถามได้ ให้ตอบสั้นๆ ว่า "ไม่พบข้อมูลในเอกสารครับ/ค่ะ"

คำถามของผู้ใช้งาน:
{question}
"""

    response = generate_answer(client, prompt)

    if response:
        ans_text = response.text

        if "[GENERAL]" in ans_text:
            ans_text = ans_text.replace("[GENERAL]", "").strip()
            retrieval = []
        else:
            no_citation_phrases = [
                "ไม่พบข้อมูลในเอกสาร",
                "ขออภัย ไม่พบข้อมูลดังกล่าว"
            ]
            for phrase in no_citation_phrases:
                if phrase in ans_text:
                    retrieval = []
                    break

        return {
            "answer": ans_text,
            "retrieval": retrieval
        }
    else:
        return {
            "answer": "ระบบ AI ไม่สามารถประมวลผลคำตอบได้ในขณะนี้ครับ",
            "retrieval": []
        }
