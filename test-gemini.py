import os
import google.generativeai as genai
from dotenv import load_dotenv

# Tải API key từ file .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Cấu hình thư viện genai của Google
genai.configure(api_key=api_key)

print("Đang quét danh sách các Model khả dụng...\n")
print("-" * 50)

# Duyệt qua danh sách các model và chỉ in ra những model hỗ trợ "generateContent" (Tạo văn bản)
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"✅ Tên Model: {m.name}")

    print("-" * 50)
    print("MẸO: Hãy copy cái tên nằm sau chữ 'models/' để dùng cho LangChain.")
except Exception as e:
    print(f"Lỗi khi gọi API: {e}")