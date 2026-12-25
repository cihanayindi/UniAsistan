# Sunucu kurulumu

Bu belge, UniAsistan'ı Docker Compose ile kendi sunucunda çalıştırmayı anlatır.

## 1. Ayarlar

```bash
cp .env.example .env
cp backend/.env.production.example backend/.env.production
```

- `DB_PASSWORD` ile `DATABASE_URL` içindeki şifre aynı olmalı.
- `SECRET_KEY` için `openssl rand -hex 32` çıktısını kullan.
- `GOOGLE_API_KEY` veya `VERTEX_PROJECT` değerlerinden birini doldur.
- Kendi alan adını kullanacaksan `NEXT_PUBLIC_API_URL` ve `CORS_ORIGINS` değerlerini de değiştir.

## 2. Index

`rag/pipeline` çıktısını sunucuda `rag/output/` altına koy:

```
rag/output/faiss/index.faiss
rag/output/faiss/index.pkl
rag/output/chunks/university_chunks.jsonl
```

`index.pkl` bir pickle dosyasıdır. Yalnızca kendi ürettiğin index'i kullan.

## 3. Başlatma

```bash
docker compose up -d --build
docker compose exec backend alembic upgrade head
```

## Vertex AI

Servis hesabı anahtarını depo köküne `gcp-key.json` adıyla koy ve ek dosyayla başlat:

```bash
docker compose -f docker-compose.yml -f docker-compose.vertex.yml up -d --build
```

## HTTPS

1. Alan adın için Let's Encrypt sertifikası al.
2. `nginx/nginx.https.example.conf` dosyasını `nginx/nginx.https.conf` olarak kopyala.
3. İçindeki `ornek.com` değerlerini kendi alan adınla değiştir.
4. Ek dosyayla başlat:

```bash
docker compose -f docker-compose.yml -f docker-compose.https.yml up -d --build
```

## Notlar

- Kod değişince imajları yeniden derle: `docker compose up -d --build`.
- Embedding modeli ilk açılışta indirilir ve belleğe yüklenir; bu biraz sürebilir.
- `bcrypt==4.0.1` sürümünü değiştirme; yeni sürümler `passlib` ile uyumsuz.
- Backend imajını herkese açık bir kayıt deposuna göndermeden önce içinde gizli dosya olmadığını kontrol et.
