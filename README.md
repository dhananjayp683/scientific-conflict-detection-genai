# Scientific Conflict Detection with Generative AI

Course project for "Engineering with Generative AI" (RPTU Kaiserslautern-Landau, Winter Semester 2026/27).  
This repository tracks the three-stage progression for detecting and explaining disagreements across scientific research paper pairs:
1. Assignment 1: Prompting strategies on paper abstracts/sections
2. Assignment 2: Retrieval-Augmented Generation (RAG) over full-text PDFs
3. Assignment 3: Agentic AI verification workflows

# Repository Structure

text
scientific-conflict-detection-genai/
├── gold_labels/           # Reference JSON annotations for the 3 paper pairs
│   ├── pair1.json
│   ├── pair2.json
│   └── pair3.json
├── data/                  # Input paper abstracts (and full-text PDFs for Assignment 2)
│   └── abstracts.json
├── src/                   # Python scripts for prompting and conflict detection
│   └── detect_conflicts.py
├── outputs/               # Generated LLM JSON outputs per pair and strategy
├── requirements.txt
└── README.md


# Paper Pairs (Biology / Biomedical Domain)
Pair 1 (`methodological_disagreement`): Sorrells et al. (2018) vs. Boldrini et al. (2018) — Adult human hippocampal neurogenesis
Pair 2 (`replication_failure`): Sugahara et al. (2010) vs. Mantis et al. (2017) — iRGD peptide co-administration with doxorubicin in prostate cancer
Pair 3 (`effect_size_disagreement`): Castellarin et al. (2012) vs. Repass et al. (2018) — Fusobacterium nucleatum abundance in colorectal carcinoma

# How to Run & Reproduce Outputs (Assignment 1)

1. # Clone the repository:
   ```bash
   git clone https://github.com
   cd scientific-conflict-detection-genai
   ```

2. # Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. # Set your API key:
   Create a `.env` file in the root directory (or export the environment variable):
   ```env
   LLM_API_KEY=your_api_key_here
   ```

4. # Run the prompting experiment:
   ```bash
   python src/detect_conflicts.py
   ```
   This runs 2 prompting strategies across all three paper pairs and saves the predicted JSON outputs (`conflicting_claim`, `conflict_type`, and `explanation`) into the `outputs/` folder.

