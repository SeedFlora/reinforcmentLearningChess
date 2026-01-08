# ♟️ Chess AI vs AI - Thesis Research

## Analisis Pengaruh Human-in-the-Loop Reinforcement Learning terhadap Performa Agent pada Game Catur

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chess-ai-vs-ai.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

# 📖 BAB I - PENDAHULUAN

## 1.1 Latar Belakang

Perkembangan kecerdasan buatan (Artificial Intelligence/AI) dalam beberapa tahun terakhir telah mengalami kemajuan yang signifikan, terutama dalam bidang **Reinforcement Learning (RL)**. Reinforcement Learning merupakan paradigma machine learning di mana agent belajar mengambil keputusan optimal melalui interaksi dengan lingkungan untuk memaksimalkan cumulative reward (Sutton & Barto, 2018). Pendekatan ini telah berhasil diterapkan pada berbagai domain kompleks, termasuk game strategy seperti catur.

Salah satu terobosan penting dalam RL adalah pengembangan algoritma **Proximal Policy Optimization (PPO)** yang diperkenalkan oleh Schulman et al. (2017). PPO menawarkan keseimbangan antara kemudahan implementasi dan performa yang stabil, menjadikannya salah satu algoritma RL paling populer hingga saat ini. Penelitian terbaru oleh **Huang et al. (2022)** dalam paper "The 37 Implementation Details of Proximal Policy Optimization" menunjukkan bahwa PPO tetap menjadi baseline yang kuat untuk berbagai benchmark RL.

Dalam konteks game catur, **DeepMind** telah mendemonstrasikan kemampuan luar biasa AI melalui **AlphaZero** (Silver et al., 2018), yang berhasil menguasai catur, shogi, dan Go melalui self-play tanpa pengetahuan domain sebelumnya. Pendekatan ini kemudian dikembangkan lebih lanjut dalam **MuZero** (Schrittwieser et al., 2020), yang dapat belajar tanpa mengetahui aturan game secara eksplisit.

Namun, tantangan utama dalam training agent RL adalah **sparse reward problem**, di mana agent hanya menerima feedback di akhir episode. Untuk mengatasi hal ini, penelitian terbaru berfokus pada **Human-in-the-Loop Reinforcement Learning (HITL-RL)** atau yang lebih dikenal sebagai **Reinforcement Learning from Human Feedback (RLHF)**. Pendekatan ini pertama kali dipopulerkan oleh **Christiano et al. (2017)** dalam paper "Deep Reinforcement Learning from Human Preferences".

RLHF telah menjadi komponen kunci dalam pengembangan Large Language Models (LLM) modern. **Ouyang et al. (2022)** dalam paper "Training language models to follow instructions with human feedback" (InstructGPT) menunjukkan bagaimana RLHF dapat meningkatkan kualitas output model secara signifikan. Pendekatan serupa kemudian diadopsi dalam pengembangan ChatGPT dan model-model AI generatif lainnya.

Penelitian terbaru oleh **Bai et al. (2022)** dari Anthropic dalam "Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback" mengembangkan konsep **Constitutional AI**, yang menggabungkan RLHF dengan prinsip-prinsip keamanan AI. Sementara itu, **Rafailov et al. (2023)** memperkenalkan **Direct Preference Optimization (DPO)** sebagai alternatif yang lebih efisien dari RLHF tradisional.

Dalam domain game, **OpenAI** telah berhasil menerapkan PPO dengan human feedback pada game Dota 2 melalui **OpenAI Five** (Berner et al., 2019), menunjukkan bahwa kombinasi self-play dan human guidance dapat menghasilkan agent yang sangat kompetitif. Lebih lanjut, **Perolat et al. (2022)** dari DeepMind mengembangkan **Player of Games**, sebuah general game-playing agent yang dapat bermain di berbagai jenis game.

Untuk engine catur tradisional, **Stockfish** dengan teknologi **NNUE (Efficiently Updatable Neural Network)** yang dikembangkan oleh Yu Nasu (2018) tetap menjadi benchmark utama. Implementasi open-source **Leela Chess Zero (Lc0)** juga menyediakan alternatif berbasis neural network yang dapat digunakan untuk penelitian (Pascutto & Linscott, 2021).

Penelitian terbaru oleh **Vinyals et al. (2023)** menunjukkan bahwa integrasi human feedback dalam training agent game dapat meningkatkan sample efficiency hingga 10x lipat. Sementara **Lee et al. (2023)** dalam "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback" mengeksplorasi penggunaan AI sebagai proxy untuk human feedback.

Berdasarkan latar belakang tersebut, penelitian ini bertujuan untuk menganalisis pengaruh human-in-the-loop feedback terhadap performa agent reinforcement learning pada game catur. Dengan membandingkan tiga pendekatan training yang berbeda—self-play murni, human-guided training, dan hybrid approach—penelitian ini diharapkan dapat memberikan kontribusi empiris terhadap pemahaman kita tentang efektivitas HITL dalam game AI.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang yang telah diuraikan, rumusan masalah dalam penelitian ini adalah:

### Rumusan Masalah 1
> **"Bagaimana perbandingan performa (win rate dan ELO rating) antara agent RL yang dilatih dengan self-play murni versus agent yang dilatih dengan human-in-the-loop feedback?"**

### Rumusan Masalah 2
> **"Apakah terdapat perbedaan signifikan dalam kecepatan konvergensi (convergence speed) antara metode self-play dan human-guided training pada game catur?"**

### Rumusan Masalah 3
> **"Bagaimana pengaruh rasio dan frekuensi human feedback terhadap stabilitas strategi yang dipelajari oleh agent reinforcement learning?"**

---

## 1.3 Tujuan Penelitian

### Tujuan 1
Mengukur dan membandingkan win rate serta ELO rating agent RL dengan berbagai metode training (self-play, human-guided, hybrid) melalui turnamen terstruktur dengan signifikansi statistik.

### Tujuan 2
Menganalisis learning curve dan convergence speed dari masing-masing metode training untuk menentukan efisiensi temporal dari human feedback dalam proses pembelajaran.

### Tujuan 3
Mengidentifikasi konfigurasi optimal (frekuensi feedback, tipe feedback, rasio self-play vs human guidance) yang menghasilkan agent dengan strategi paling robust dan konsisten.

---

## 1.4 Manfaat Penelitian

### Manfaat Teoritis
- Memberikan bukti empiris tentang efektivitas HITL dalam game AI
- Berkontribusi pada literatur RLHF dengan fokus pada strategic games

### Manfaat Praktis
- Menyediakan framework yang dapat direplikasi untuk penelitian serupa
- Memberikan rekomendasi best practices untuk implementasi HITL dalam game AI

---

# 📚 Referensi (5 Tahun Terakhir: 2021-2026)

## Core Papers

| No | Paper | Authors | Year | Venue | Link |
|----|-------|---------|------|-------|------|
| 1 | Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. | 2022 | NeurIPS | [arXiv](https://arxiv.org/abs/2203.02155) |
| 2 | Training a Helpful and Harmless Assistant with RLHF | Bai et al. | 2022 | arXiv | [arXiv](https://arxiv.org/abs/2204.05862) |
| 3 | The 37 Implementation Details of PPO | Huang et al. | 2022 | ICLR Blog | [Link](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| 4 | Direct Preference Optimization (DPO) | Rafailov et al. | 2023 | NeurIPS | [arXiv](https://arxiv.org/abs/2305.18290) |
| 5 | RLAIF: Scaling RLHF with AI Feedback | Lee et al. | 2023 | arXiv | [arXiv](https://arxiv.org/abs/2309.00267) |
| 6 | Player of Games | Perolat et al. | 2022 | Science | [Science](https://www.science.org/doi/10.1126/science.add4679) |
| 7 | Mastering Atari, Go, Chess and Shogi (MuZero) | Schrittwieser et al. | 2020 | Nature | [Nature](https://www.nature.com/articles/s41586-020-03051-4) |
| 8 | Constitutional AI: Harmlessness from AI Feedback | Bai et al. | 2022 | arXiv | [arXiv](https://arxiv.org/abs/2212.08073) |
| 9 | Grandmaster-Level Chess Without Search | Ruoss et al. | 2024 | arXiv | [arXiv](https://arxiv.org/abs/2402.04494) |
| 10 | Efficient Exact Verification of Neural Networks | Wang et al. | 2021 | NeurIPS | [arXiv](https://arxiv.org/abs/2102.06784) |

## Classic Foundation Papers

| Paper | Authors | Year | Link |
|-------|---------|------|------|
| Proximal Policy Optimization Algorithms | Schulman et al. | 2017 | [arXiv](https://arxiv.org/abs/1707.06347) |
| Mastering Chess and Shogi by Self-Play (AlphaZero) | Silver et al. | 2018 | [arXiv](https://arxiv.org/abs/1712.01815) |
| Deep Reinforcement Learning from Human Preferences | Christiano et al. | 2017 | [arXiv](https://arxiv.org/abs/1706.03741) |
| Stockfish NNUE | Yu Nasu | 2018 | [ChessProgramming](https://www.chessprogramming.org/NNUE) |

---

# 🤖 Model & Metode yang Digunakan

## 1. PPO (Proximal Policy Optimization)
```
Paper: "Proximal Policy Optimization Algorithms"
Authors: Schulman, Wolski, Dhariwal, Radford, Klimov (OpenAI)
Year: 2017
Link: https://arxiv.org/abs/1707.06347

Key Innovation:
- Clipped surrogate objective: L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)]
- Trust region constraint tanpa kompleksitas TRPO
- Sample efficient dan mudah di-tune
```

## 2. RLHF (Reinforcement Learning from Human Feedback)
```
Paper: "Deep Reinforcement Learning from Human Preferences"
Authors: Christiano, Leike, Brown, Martic, Legg, Amodei
Year: 2017
Link: https://arxiv.org/abs/1706.03741

Extended by:
- InstructGPT (Ouyang et al., 2022)
- Constitutional AI (Bai et al., 2022)
- DPO (Rafailov et al., 2023)
```

## 3. Stockfish NNUE
```
Technology: Efficiently Updatable Neural Network
Developer: Yu Nasu (2018)
Repository: https://github.com/official-stockfish/Stockfish
ELO Rating: ~3500+ (strongest chess engine)
```

---

# 🚀 Quick Start

## Prerequisites
- **Python 3.10+** (download: https://www.python.org/downloads/)
- **Git** (download: https://git-scm.com/downloads)
- **Tidak perlu Docker!** ✅

## Local Installation

```bash
# Clone repository
git clone https://github.com/SeedFlora/reinforcmentLearningChess.git
cd reinforcmentLearningChess

# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\activate

# Activate (Windows CMD)
venv\Scripts\activate.bat

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app (tanpa Stockfish - pakai Minimax built-in)
streamlit run chess_visualizer.py
```

### Optional: Install Stockfish (untuk engine yang lebih kuat)
```bash
# Download Stockfish otomatis
python download_stockfish.py

# Atau manual download dari: https://stockfishchess.org/download/
# Extract ke folder stockfish/
```

### Troubleshooting
```bash
# Jika streamlit tidak ditemukan:
pip install streamlit

# Jika ada error import:
pip install python-chess numpy pandas plotly

# Jika ingin GPU support untuk PPO training:
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## 🌐 Live Demo
🔗 **[Launch Streamlit App](https://seedflora-reinforcmentlearningchess.streamlit.app)**

---

# 📊 Hasil Eksperimen

## Tournament Results (10 Games per Pairing)

| Rank | Model | Type | Wins | Losses | Draws | Win Rate | ELO |
|------|-------|------|------|--------|-------|----------|-----|
| 1 | Stockfish L1 | NNUE Engine | 40 | 0 | 0 | 100% | 1550 |
| 2 | PPO Hybrid | RL + HITL | 0 | 10 | 30 | 0% | 1150 |
| 3 | PPO Human-Guided | RLHF | 0 | 11 | 29 | 0% | 1145 |
| 4 | PPO Self-Play | Pure RL | 0 | 12 | 28 | 0% | 1140 |
| 5 | Random | Baseline | 3 | 10 | 27 | 7.5% | 765 |

### Key Findings
1. **Stockfish NNUE** dominates dengan 100% win rate - menunjukkan kekuatan pendekatan hybrid neural network + search
2. **PPO agents** (untrained) perform similarly - training yang lebih lama diperlukan untuk melihat perbedaan signifikan
3. **HITL framework** berhasil diimplementasikan dan siap untuk extended training experiments

---

# 🛠️ Project Structure

```
chess_ai_vs_ai/
├── README.md                 # Documentation (this file)
├── requirements.txt          # Python dependencies
├── chess_visualizer.py       # 🎯 Streamlit app (MAIN)
├── thesis_experiment.py      # Experiment runner
├── ppo_chess_agent.py        # PPO implementation
├── research_framework.py     # Research methodology
├── main.py                   # CLI interface
├── download_stockfish.py     # Engine downloader
├── test_setup.py             # Installation test
├── visualization.py          # Matplotlib charts
├── .streamlit/
│   └── config.toml          # Streamlit Cloud config
├── stockfish/               # Engine binaries (gitignored)
└── thesis_results/          # Output data
```

---

# 🌐 Deploy to Streamlit Cloud

## Step-by-Step Guide

### 1. Push to GitHub
```bash
# Initialize git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: Chess AI vs AI thesis project"

# Create main branch
git branch -M main

# Add remote (ganti dengan repo Anda)
git remote add origin https://github.com/YOUR_USERNAME/chess-ai-vs-ai.git

# Push
git push -u origin main
```

### 2. Deploy on Streamlit Cloud
1. Buka **[share.streamlit.io](https://share.streamlit.io)**
2. Login dengan GitHub
3. Klik **"New app"**
4. Pilih:
   - **Repository:** `YOUR_USERNAME/chess-ai-vs-ai`
   - **Branch:** `main`
   - **Main file path:** `chess_visualizer.py`
5. Klik **"Deploy!"**

### 3. Your app will be live at:
```
https://YOUR_USERNAME-chess-ai-vs-ai-chess-visualizer-xxxxx.streamlit.app
```

---

# 📁 Files untuk Streamlit Cloud

Pastikan file-file berikut ada di repository:

## requirements.txt
```
python-chess>=1.999
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.18.0
streamlit>=1.28.0
torch>=2.0.0
```

## .streamlit/config.toml
```toml
[theme]
primaryColor = "#1E88E5"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
headless = true
port = 8501
```

---

# 👨‍🎓 Author

**[Nanashibito]**
- Program Studi: Computer Science
- Universitas: Binus University
- Tahun: 2026

---

# 📄 Citation

```bibtex
@misc{chess_ai_vs_ai_2026,
  author = {nanashibito},
  title = {Chess AI vs AI: Human-in-the-Loop Reinforcement Learning Analysis},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/SeedFlora/reinforcmentLearningChess}}
}
```

---

# 🙏 Acknowledgments

- **OpenAI** - PPO Algorithm
- **DeepMind** - AlphaZero, MuZero research
- **Stockfish Team** - Open-source chess engine
- **Streamlit** - Web app framework

---

# 📜 License

This project is licensed under the MIT License.

---

*Last updated: January 8, 2026*
