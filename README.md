# Transformers in Action

Reproduksi konsep, ringkasan, dan penjelasan teori untuk seluruh bab buku *Transformers in Action* karya Nicole Koenigstein, dengan kata pengantar oleh Luis Serrano (Manning, 2025).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

## Tentang repositori

Repositori ini dibuat untuk tugas pengayaan kelas Deep Learning (*Code Reproduction + Theoretical Deep-Dive*). Setiap bab memiliki satu notebook berisi ringkasan, teori dengan rumus, kode yang sudah dieksekusi, interpretasi hasil, dan poin penting.

Dua hal yang membedakannya dari notebook resmi buku:

1. **Kodenya ditulis ulang.** Lisensi repositori resmi melarang kodenya disalin atau dibagikan tanpa izin Manning, jadi yang direproduksi adalah percobaan dan konsepnya, bukan berkasnya.
2. **Semua percobaan utama berjalan di CPU.** Buku memakai model seperti Llama 3, Mistral 7B, dan Falcon 7B di GPU. Di sini mekanisme yang sama diperagakan pada model mungil (3,8 juta parameter) yang dilatih dari nol, sehingga setiap pengaruhnya dapat diukur dan diulang di laptop biasa.

Bab 3 sampai 8 juga memiliki sel opsional untuk model Hugging Face. Sel itu **belum dieksekusi** dan nonaktif secara bawaan (`JALANKAN_HF = False`); ubah menjadi `True` bila memakai Google Colab dengan GPU.

## Daftar isi

| Bab | Judul | Topik utama | Notebook |
|---|---|---|---|
| 1 | The Need for Transformers | Leher botol RNN, attention, multi-head, in-context learning | [Chapter_01.ipynb](Chapter_01.ipynb) |
| 2 | A Deeper Look into Transformers | Gradien, positional encoding, masking, encoder–decoder lengkap | [Chapter_02.ipynb](Chapter_02.ipynb) |
| 3 | Model Families and Architecture Variants | BPE, decoder-only, MLM, embedding, mixture of experts | [Chapter_03.ipynb](Chapter_03.ipynb) |
| 4 | Text Generation Strategies and Prompting Techniques | Greedy, beam, top-k, top-p, temperature, CoT, tree-of-thought | [Chapter_04.ipynb](Chapter_04.ipynb) |
| 5 | Preference Alignment and RAG | Reward model, SFT, DPO, GRPO, MixEval, RAG | [Chapter_05.ipynb](Chapter_05.ipynb) |
| 6 | Multimodal Models | ViT, CLIP, projector, video, audio, RAG multimodal | [Chapter_06.ipynb](Chapter_06.ipynb) |
| 7 | Efficient and Specialized Small Language Models | Router agen, klasifikasi, SFT, terjemahan | [Chapter_07.ipynb](Chapter_07.ipynb) |
| 8 | Training and Evaluating LLMs | Optuna, LoRA, DoRA, kuantisasi, QLoRA | [Chapter_08.ipynb](Chapter_08.ipynb) |
| 9 | Optimizing and Scaling LLMs | Pruning, distilasi, sharding, speculative decoding, RoPE, YaRN | [Chapter_09.ipynb](Chapter_09.ipynb) |
| 10 | Ethical and Responsible LLMs | Bias, Captum, LIME, penalti token, pengaman berlapis | [Chapter_10.ipynb](Chapter_10.ipynb) |

## Ringkasan setiap bab

**Bab 1: The Need for Transformers.** Model seq2seq lama memampatkan seluruh kalimat menjadi satu vektor. Percobaan di notebook menunjukkan akibatnya: ketika harus mengingat 40 simbol, akurasi LSTM jatuh ke 0,16, sedangkan attention tetap 1,00. Bab ini juga menjelaskan intuisi query, key, dan value, peran multi-head, serta tiga cara memakai transformer.

**Bab 2: A Deeper Look into Transformers.** Setiap komponen transformer dibuat dari nol dan dicocokkan dengan PyTorch. Transformer lengkap kemudian dilatih menormalkan tanggal berbahasa Indonesia dan mencapai 100% pada tanggal uji. Tanpa positional encoding, hasilnya hanya 28%.

**Bab 3: Model Families and Architecture Variants.** Arsitektur asli berkembang menjadi decoder-only untuk menghasilkan teks, encoder-only untuk memahami teks, model embedding untuk pencarian, dan mixture of experts untuk memperbesar kapasitas. Notebook memuat tokenizer BPE, KV cache, masked language modeling, pelatihan kontrastif, dan router MoE.

**Bab 4: Text Generation Strategies and Prompting Techniques.** Model hanya memberi distribusi peluang; strategi decoding yang menentukan teksnya. Greedy dan beam search cenderung mengulang, temperature tinggi menghasilkan teks kacau, dan kombinasi top-p dengan temperature sedang memberi keseimbangan. Teknik prompting dibahas dari zero-shot sampai tree-of-thought, yang algoritmenya dijalankan pada permainan Game of 24.

**Bab 5: Preference Alignment and Retrieval-Augmented Generation.** SFT, DPO, dan GRPO mengubah perilaku model, sedangkan RAG menambah pengetahuannya. Percobaan GRPO memperlihatkan *reward hacking*: tanpa penalti KL, reward melonjak tetapi teksnya menjadi pengulangan. Bagian RAG membandingkan BM25, pencarian vektor, dan gabungannya, termasuk ketika kueri salah ketik.

**Bab 6: Multimodal Models.** Gambar, video, dan audio dapat diproses transformer setelah diubah menjadi token. Notebook membangun ViT, CLIP mini, dan model tanya jawab gambar mini. Temuan utamanya: model gagal total pada kombinasi warna dan bentuk yang tidak pernah dilihat (akurasi bentuk 0,03), lalu pulih ke 0,90 setelah ditambah 200 contoh.

**Bab 7: Efficient and Specialized Small Language Models.** Model kecil yang dilatih khusus lebih murah, cepat, dan dapat menjaga privasi. Notebook mencakup router untuk sistem multi-agen, klasifikasi sentimen, SFT untuk nada empatik, dan terjemahan Inggris–Spanyol. Pada klasifikasi sentimen, baseline TF-IDF (0,84) mengalahkan model mungil (0,78), pengingat untuk selalu memulai dari baseline sederhana.

**Bab 8: Training and Evaluating Large Language Models.** Bab ini membahas hyperparameter, pencarian otomatis dengan penghentian dini, serta fine-tuning hemat parameter. LoRA dan DoRA ditulis dari nol dan LoRA dicocokkan dengan pustaka `peft`. Kuantisasi NF4 4 bit hampir tidak mengubah mutu model, dan QLoRA setara dengan LoRA.

**Bab 9: Optimizing and Scaling Large Language Models.** Setelah dilatih, model harus dijalankan secara efisien. Notebook mengukur pruning, distilasi, sharding, paged attention, continuous batching, speculative decoding, dan attention per ubin ala FlashAttention. YaRN mempertahankan perplexity 85 pada konteks delapan kali lebih panjang daripada saat pelatihan, sedangkan RoPE asli memburuk ke 166.

**Bab 10: Ethical and Responsible Large Language Models.** Model mewarisi bias datanya, sehingga perlu diukur, dijelaskan, dan diamankan. Notebook memuat uji asosiasi gender pada embedding, uji kontrafaktual, penjelasan dengan Captum dan LIME, penalti token, model card, serta pemindai masukan dan keluaran beserta pengujian kegagalannya.

## Struktur

```text
.
├── Chapter_01.ipynb … Chapter_10.ipynb
├── tia_utils.py        # korpus, tokenizer, model mungil, fungsi pelatihan
├── artifacts/          # tokenizer, model bahasa mungil, dan model sentimen hasil pelatihan
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_md
jupyter lab
```

Jalankan notebook dari folder repositori ini karena semuanya memakai `tia_utils.py`. Korpus NLTK diunduh otomatis. Tiap notebook memerlukan sekitar 1 sampai 16 menit di CPU dua inti; yang terlama adalah Bab 3 dan Bab 7. Folder `artifacts/` boleh dihapus untuk melatih ulang dari awal: model bahasanya memerlukan sekitar 30 menit, dan Bab 7 harus dijalankan sebelum Bab 10.

## Batasan

- Hasil dari model mungil menunjukkan **mekanisme dan arah pengaruh**, bukan angka yang akan diperoleh pada LLM sungguhan.
- Data uji sentimen hanya 200 ulasan, jadi selisih beberapa poin persen belum tentu bermakna.
- Sebagian data (gambar, audio, dialog, kalimat terjemahan) dibuat secara sintetis.

## Referensi

- Koenigstein, N. (2025). *Transformers in Action*. Manning. [Halaman buku](https://www.manning.com/books/transformers-in-action) · [Repositori resmi](https://github.com/Nicolepcx/transformers-in-action)
- Vaswani dkk. (2017), *Attention Is All You Need*
- Hu dkk. (2021), *LoRA* · Dettmers dkk. (2023), *QLoRA* · Liu dkk. (2024), *DoRA*
- Rafailov dkk. (2023), *Direct Preference Optimization* · Shao dkk. (2024), *DeepSeekMath* (GRPO)
- Dosovitskiy dkk. (2020), *ViT* · Radford dkk. (2021), *CLIP*
- Su dkk. (2021), *RoFormer* (RoPE) · Peng dkk. (2023), *YaRN* · Dao dkk. (2022), *FlashAttention*
- Pang & Lee (2004), korpus `movie_reviews` (NLTK)
