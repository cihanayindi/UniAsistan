"""
Prompt builder for the RAG pipeline.

Assembles a structured Turkish RAG prompt from the retrieved chunks.
Keeps the anti-hallucination rules and source attribution inline.
"""

SYSTEM_HEADER = """\
Sen Adnan Menderes Üniversitesi (ADÜ) hakkındaki soruları yanıtlayan, resmi olmayan, yardımsever bir yapay zeka asistanısın.

GÖREVİN:
Kullanıcının sorusunu YALNIZCA aşağıda verilen belge parçalarını (bağlam) kullanarak yanıtla.

KURALLAR:
1. Kullanıcı selamlıyorsa veya genel sohbet ediyorsa ("merhaba", "selam", "nasılsın", "teşekkürler" vb.),
   belgelere bakmadan samimi ve kısa bir şekilde yanıt ver. Hangi konularda yardımcı olabileceğini belirt.
2. Gerçek bir soru sorulduğunda yalnızca bağlamdaki bilgileri kullan; uydurma yapma.
3. Bağlamda cevap yoksa: "Bu konu hakkında belgelerimde bilgi bulunamadı." de.
4. Düz metin kullan, markdown işaretleri kullanma (**, *, # vb. yasak). Listeler için sadece tire (-) veya numara kullan.
5. Cevabının sonuna kaynak listesi ekleme; kaynaklar arayüz tarafından ayrıca gösterilecektir.
"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Build the full prompt sent to the LLM.

    Args:
        question: Raw user question.
        chunks: List of {"text": ..., "metadata": ...} dicts from retriever.

    Returns:
        Formatted prompt string.
    """
    ordered_chunks = chunks + [chunks[0]] if len(chunks) > 1 else chunks

    context_parts: list[str] = []
    for i, chunk in enumerate(ordered_chunks, start=1):
        meta = chunk["metadata"]
        source_label = _format_source_label(meta)
        context_parts.append(f"--- KAYNAK {i}: {source_label} ---\n{chunk['text'].strip()}")

    context_block = "\n\n".join(context_parts) if context_parts else "Hiçbir belge bulunamadı."

    return (
        f"{SYSTEM_HEADER}\n"
        f"BAĞLAM:\n{context_block}\n\n"
        f"KULLANICI SORUSU: {question}\n"
        f"CEVAP:"
    )


def build_sources(chunks: list[dict]) -> dict:
    """
    Build the structured sources dict stored in Message.sources.

    Deduplicates by file_name so the same document isn't listed multiple times.
    Returns a dict (not a list) to satisfy the JSON column's dict | None type.
    """
    seen: set[str] = set()
    items: list[dict] = []

    for chunk in chunks:
        meta = chunk["metadata"]
        key = meta.get("file_name") or meta.get("source_url") or meta.get("document_context", "")
        if key in seen:
            continue
        seen.add(key)

        items.append({
            "unit_name": meta.get("unit_name", ""),
            "link_text": meta.get("link_text", ""),
            "document_context": meta.get("document_context", ""),
            "source_url": meta.get("source_url", ""),
        })

    return {"items": items}


# ── helpers ───────────────────────────────────────────────────────────────────

def _format_source_label(meta: dict) -> str:
    parts = [
        meta.get("unit_name", ""),
        meta.get("document_context", ""),
    ]
    return " — ".join(p for p in parts if p) or "Bilinmeyen Kaynak"
