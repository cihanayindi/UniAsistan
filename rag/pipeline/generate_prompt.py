"""
generate_prompt.py
FAISS veritabanından bağlamı (context) çeker ve LLM arayüzlerine 
(ChatGPT, Claude vb.) kopyalayıp yapıştırmalık hazır bir "RAG Prompt" üretir.
"""

from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ── Ayarlar ───────────────────────────────────────────────────────────────────
FAISS_DIR = Path(__file__).resolve().parent.parent / "output" / "faiss"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

# Değiştirebileceğiniz Test Parametreleri
SORU = "Dekanın görevleri nelerdir?"  # LLM'ye sormak istediğiniz soru
HEDEF_FAKULTE = "Mühendislik Fakültesi" # Tüm üniversite için None yapabilirsiniz
TOP_K = 4  # Kaç adet belge parçası (chunk) getirilsin?

def main():
    print("Vektör veritabanı yükleniyor (Lütfen bekleyin)...\n")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )
    
    db = FAISS.load_local(str(FAISS_DIR), embeddings, allow_dangerous_deserialization=True)

    # 1. Arama İşlemi (Filtreli veya Filtresiz)
    if HEDEF_FAKULTE:
        results = db.similarity_search(SORU, k=TOP_K, filter={"unit_name": HEDEF_FAKULTE}, fetch_k=500)
    else:
        results = db.similarity_search(SORU, k=TOP_K)

    # 2. Bağlamı (Context) Oluşturma
    context_text = ""
    for i, r in enumerate(results, 1):
        kaynak = r.metadata.get("document_context", "Bilinmeyen Kaynak")
        icerik = r.page_content.strip()
        context_text += f"--- KAYNAK {i} : {kaynak} ---\n{icerik}\n\n"

    if not context_text:
        context_text = "Hiçbir bağlam (belge) bulunamadı."

    # 3. Mükemmel RAG Prompt'u (Sistem Talimatı + Bağlam + Soru)
    prompt = f"""Sen Adnan Menderes Üniversitesi (ADÜ) öğrencileri ve personeli için geliştirilmiş, üniversiteyi resmi olarak temsil etmeyen, kibar ve yardımcı bir yapay zeka asistanısın.

GÖREVİN:
Kullanıcının sorusunu SADECE aşağıda sana sağlanan "BAĞLAM (CONTEXT)" bilgilerini kullanarak cevaplamaktır.

KURALLAR:
1. Eğer sorunun cevabı aşağıdaki bağlamda yoksa, kesinlikle kendi bilgilerini kullanıp uydurma (halüsinasyon yapma). Sadece "Maalesef bu konu hakkında güncel bir bilgiye ulaşamadım" de.
2. Cevabını verirken resmi ve anlaşılır bir Türkçe kullan. Maddeleme (bullet points) yaparak okunabilirliği artır.
3. Cevabının sonunda veya içinde bilgiyi hangi kaynaklardan aldığını (Örn: "Mühendislik Fakültesi Görev Tanımları belgesine göre...") kısaca belirt.

BAĞLAM (CONTEXT) BAŞLANGICI:
{context_text}
BAĞLAM (CONTEXT) BİTİŞİ.

KULLANICI SORUSU: 
{SORU}
"""

    # Çıktıyı Ekrana Yazdır (Kopyalamaya Hazır Formatta)
    print("=" * 80)
    print("👇 AŞAĞIDAKİ METNİ KOPYALAYIP CHATGPT VEYA CLAUDE'A YAPIŞTIRIN 👇")
    print("=" * 80)
    print(prompt)
    print("=" * 80)

if __name__ == "__main__":
    main()