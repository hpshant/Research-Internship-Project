# Document Intelligence Studio

A Streamlit application for summarizing documents and answering questions with supporting passages. The project extends the original PDF and FLAN-T5 notebook into reusable Python modules and a browser interface.

## Features

- Upload PDF, DOCX and TXT documents up to 20 MB.
- Generate a downloadable extractive summary using TF-IDF sentence ranking and redundancy reduction.
- Ask questions and view matching sentences with section references.
- Optionally use Sentence Transformers for semantic retrieval and FLAN-T5 for generated answers.
- Explore the shared pipeline in a Jupyter notebook.

## Project structure

```text
Document-Intelligence-App/
├── app.py                      # Streamlit interface
├── src/
│   ├── documents.py            # Extraction and overlapping chunks
│   ├── analysis.py             # Summarization and retrieval
│   └── ai.py                   # Optional transformer models
├── notebooks/
│   └── document_intelligence.ipynb
├── examples/
│   └── sample.txt
├── requirements.txt           # Default app dependencies
├── requirements-ai.txt        # Optional local AI dependencies
└── .gitignore
```

## Run on Windows

Install Python 3.11, open PowerShell in this folder and create an environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address displayed by Streamlit. Upload `examples/sample.txt` to try the app.

## Enable optional AI answers

Install the additional dependencies in the same environment and restart the app.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose **AI generated** in the sidebar. The first request downloads `all-MiniLM-L6-v2` and `flan-t5-base` from Hugging Face. This requires internet access, disk space and more RAM. The models run locally in the app process. The default extractive mode works without these downloads.

## How it works

1. Extract text from the uploaded document and retain PDF page numbers.
2. Split text into overlapping passages.
3. Rank sentences using TF-IDF to form a summary.
4. Retrieve passages for each question using TF-IDF or optional semantic embeddings.
5. Return matching sentences or generate an answer from the retrieved context.

For DOCX and TXT, the reference is a single text section. For PDFs, section numbers correspond to original page numbers. Generated answers can be incorrect, so check the supporting passages.

## Notebook

Open `notebooks/document_intelligence.ipynb` in Jupyter with the project environment selected. Install Jupyter separately if needed. The notebook uses the same modules and sample file as the app.

## Hosting

The default `requirements.txt` is intended for Streamlit Community Cloud. Push this folder's contents to a GitHub repository and select `app.py` as the entrypoint when creating the app. To enable the optional AI mode in a hosted environment, add the AI dependencies to the deployed requirements and confirm the host has enough memory and disk space.

## Limitations

- Scanned PDFs require OCR before upload.
- Text extraction can lose complex layouts and tables.
- Extractive summaries use up to the first 1,500 sentences.
- Retrieval and generated responses are not guaranteed to answer every question.
- Avoid uploading confidential documents to a publicly hosted demo.
