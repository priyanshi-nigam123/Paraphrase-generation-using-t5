# Paraphrase Generator using T5

An English paraphrase generator built by fine-tuning **T5-base** on the **PAWS** dataset, with a **Streamlit** web app on top. Type a sentence and get up to three natural rewrites that keep the original meaning.

**Live demo:** https://paraphrase-generation-using-t5-c5bvtds9tqcyufmvwxnuud.streamlit.app/
**Model on Hugging Face:** https://huggingface.co/Priyanshii123/paraphrase-t5

<img width="1907" height="846" alt="image" src="https://github.com/user-attachments/assets/5a8998b8-e4fc-44ea-aeb0-fa59f7bfbff8" />


## Why this project

Rewriting a sentence without changing its meaning is useful for writing assistants, data augmentation and plagiarism-safe rewording. The goal here was to fine-tune a pretrained sequence-to-sequence model for this task and ship it as a usable app.

## Features

- Generates up to 3 distinct paraphrases per sentence
- Filters out outputs that just copy the input
- Filters out outputs that drift from the original meaning or change length too much
- Clean web interface with example sentences and a paraphrase-count slider

## How it works

### 1. Data
- Dataset: [PAWS](https://huggingface.co/datasets/google-research-datasets/paws) (`labeled_final`), using only the pairs labeled as paraphrases
- PAWS pairs are intentionally very similar, which made an early version of the model mostly copy its input
- Fix: pairs were filtered by word-order similarity (`difflib.SequenceMatcher` ratio below 0.7), leaving about **2,070** training pairs
- Input format: `paraphrase: <sentence>`

### 2. Training
| Setting | Value |
|---|---|
| Base model | `t5-base` |
| Epochs | 3 |
| Learning rate | 1e-4 |
| Batch size | 8 (gradient accumulation 2) |
| Max length | 128 tokens |
| Precision | fp16 |
| Padding in labels | masked with `-100` |

| Epoch | Training loss | Validation loss |
|---|---|---|
| 1 | 1.548 | 0.609 |
| 2 | 1.209 | 0.594 |
| 3 | 1.022 | 0.598 |

The best checkpoint (epoch 2, validation loss 0.594) was kept.

<img width="1213" height="309" alt="image" src="https://github.com/user-attachments/assets/b4878e99-0ded-40a7-8cd6-8f37d51c05eb" />


### 3. Generation
For each input sentence the app:
1. Generates candidates with beam search (10 beams) and low-temperature sampling
2. Removes copies of the input, outputs that lose too many of the original content words, and outputs with a very different length
3. Ranks the remaining candidates by the model's own likelihood score
4. Keeps the top results that are different enough from each other (up to 3)

## Results

| Metric | Score |
|---|---|
| BLEU | 51.31 |
| ROUGE-1 | 0.92 |
| ROUGE-2 | 0.68 |
| ROUGE-L | 0.74 |
| Copy rate (output equals input) | 26% |

*Evaluated on 100 held-out PAWS test pairs.*

### Example

**Input:** The quick brown fox jumps over the lazy dog.

1. The fast brown fox jumps over the lazy dog.
2. The quick brown fox leaps over the lazy dog.
3. The rapid brown fox jumps over the lazy dog.

## Tech stack

Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, Streamlit, Google Colab (training)

## Run locally

```bash
git clone https://github.com/priyanshi-nigam123/Paraphrase-generation-using-t5
cd Paraphrase-generation-using-t5
pip install -r requirements.txt
streamlit run app.py
```

The model is downloaded automatically from Hugging Face on first run (about 900 MB).

## Project structure

```
├── app.py                                  
├── requirements.txt
├── Paraphrase_generation_using_t5.ipynb    
└── images/                                 
```

## Limitations

- The model was trained on only about 2,000 filtered pairs, so many paraphrases are small rewrites (a word swapped for a synonym) rather than full restructuring
- PAWS is built from Wikipedia and Quora-style text, so very informal or technical sentences may work less well
- On CPU, generating results for one sentence can take 20 to 40 seconds because many candidates are scored

## Future work

- Mix in additional paraphrase datasets for more varied rewrites
- Add a semantic similarity check (sentence embeddings) to better guard the meaning
- Speed up generation for CPU deployment

## Author

**Priyanshi Nigam**
GitHub: [priyanshi-nigam123](https://github.com/priyanshi-nigam123) · Hugging Face: [Priyanshii123](https://huggingface.co/Priyanshii123)
