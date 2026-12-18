# Financial News NLP: Entity & Relation Extraction

An end-to-end NLP project for finding financial entities and the directed relationships between them. The pipeline combines financial-domain language modeling, span-aware NER, relation classification, and an evaluation that measures what happens when predicted entities—not just gold annotations—feed the relation model.

## Results at a glance

Held-out FIRE test-set results recorded in [`Project_NLP.ipynb`](Project_NLP.ipynb):

| Task | Model / evaluation setup | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| NER | spaCy baseline | 0.749 | 0.693 | 0.720 |
| NER | Shared FinBERT model | 0.802 | 0.858 | **0.829** |
| Relation extraction | TF-IDF + logistic regression, gold entity pairs | 0.645 | 0.791 | 0.711 |
| Relation extraction | FinBERT relation head, gold entities (oracle) | 0.629 | 0.688 | 0.657 |
| Relation extraction | spaCy + logistic regression, end-to-end | 0.459 | 0.461 | 0.460 |
| Relation extraction | FinBERT NER + relation head, end-to-end | 0.502 | 0.606 | **0.549** |

**Why evaluate with predicted entities?** Oracle relation extraction supplies gold entity spans to the relation model. End-to-end evaluation first predicts spans with NER, then predicts relations between those spans. The drop from 0.657 to 0.549 F1 shows how entity errors affect downstream relation extraction.

These are the notebook's reported results, not a guarantee of performance on other data. The logistic-regression relation score uses gold entity pairs, so compare it with the other relation-pair evaluations—not with an end-to-end pipeline score.

## Pipeline

```mermaid
flowchart LR
    A["FIRE sentence tokens"] --> B["FinBERT tokenizer"]
    B --> C["Shared FinBERT encoder"]
    C --> D["NER head: BIO token labels"]
    D --> E["Align subwords to original tokens"]
    E --> F["Decode BIO labels into entity spans"]
    C --> G["Entity span representations"]
    F --> G
    G --> H["Score ordered entity pairs"]
    H --> I["Relation head"]
    I --> J["Structured entities and directed relations"]
```

### From token predictions to relations

1. Gold entity offsets use token indices with an inclusive `start` and exclusive `end`. They are converted to BIO labels for NER training.
2. The tokenizer may split one input token into multiple subwords. At prediction time, `word_ids` maps subword predictions back to the original tokens; only the first subword's label is retained for each token.
3. BIO labels are decoded into entity spans. Each span retains its text, type, and token offsets.
4. The relation head receives representations of each entity and scores **ordered** pairs of distinct entities. Relation predictions refer to positions in the entity list; direction is significant.
5. End-to-end evaluation matches a relation only when its document, head span, tail span, and relation type match the annotation.

## Data

The notebook loads the train, development, and test JSON splits from the [FIRE dataset repository](https://github.com/hmhamad/FIRE). The notebook's EDA reports **3,022 sentences, 15,311 entities, and 8,355 relations** across the loaded splits. The NER labels cover 13 entity types; the relation classifier also includes a no-relation class.

The FIRE splits are fetched by the notebook at runtime. The `train.csv` and `test.csv` files in this workspace are not the FIRE splits and are not used by this project notebook.

## Run the notebook

The notebook downloads the FIRE data and the [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) encoder, so an internet connection is required on the first run. It uses CUDA when available and otherwise runs on CPU; training is substantially faster with a supported GPU.

Create and activate a virtual environment, then install the notebook dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn spacy torch transformers seqeval tqdm
jupyter lab
```

Open `Project_NLP.ipynb` and run the cells in order. The shared FinBERT model is trained with a maximum sequence length of 256, batch size 8, 8 epochs, and AdamW learning rate `2e-5` (weight decay `0.01`). The notebook includes data inspection, preprocessing, spaCy and logistic-regression baselines, transformer training, test evaluation, and an inference example.

The training notebook saves its transformer checkpoint to `model/twoheadedmonster.pt`; the inference cells load that file. The local checkpoint is about 425 MiB, larger than GitHub's 100 MB per-file limit. Store it with Git LFS or an external model host before publishing weights; a regular GitHub clone will not include it automatically.

## Repository contents

| Path | Purpose |
|---|---|
| `Project_NLP.ipynb` | Data exploration, preprocessing, baselines, model training, evaluation, and inference |
| `model/twoheadedmonster.pt` | Locally saved shared FinBERT NER/relation-extraction checkpoint (requires Git LFS or external hosting to publish) |
| `ner_spacy_baseline/` | Saved spaCy NER baseline |

## Limitations

- Relation extraction is sensitive to NER quality: incorrect or missing spans affect which entity pairs can be scored.
- Relation labels and entity types are unevenly represented, so aggregate F1 can hide weak performance on less frequent classes.
- Inputs are truncated at 256 tokens by the notebook's tokenizer configuration.
- Results come from one dataset and one held-out split; they do not establish robustness to other financial domains or annotation schemes.
- The notebook demonstrates inference, but does not package the model as a reusable command-line tool or service.

## Model and data references

- Dataset: [FIRE](https://github.com/hmhamad/FIRE)
- Encoder: [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)

## Contribution scope

AI assistance (Copilot) was used to draft and organize this README only. This contribution does not claim authorship of the notebook, model, experiments, or the rest of the project.
