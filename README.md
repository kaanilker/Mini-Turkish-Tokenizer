# Mini Turkish Tokenizer

**A compact Turkish BPE tokenizer for small language models**
Personal project · Turkish NLP

Mini Turkish Tokenizer is a byte-pair-encoding (BPE) tokenizer with a vocabulary of 5,610 tokens. It is meant for small
Turkish language models, where a large vocabulary would take up too much of the model. It is stored in the Hugging Face
`tokenizers` format and loads with `transformers`.

## At a glance

| | |
|---|---|
| Algorithm | BPE, byte-level (5,350 merges) |
| Vocabulary | 5,610 tokens |
| Language | Turkish |
| Training data | CulturaX Turkish, 735,991 documents (author-reported) |
| Format | `tokenizer.json` for `PreTrainedTokenizerFast` |

The vocabulary size, algorithm, merge count and special tokens were read from `tokenizer.json`. The training data
details come from the author's notes and are not checked by this repository.

### Special tokens

| Token | ID |
|---|---|
| `<pad>` | 0 |
| `<unk>` | 1 |
| `<bos>` | 2 |
| `<eos>` | 3 |

## Usage

```sh
pip install transformers
```

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("kaanilker/mini-turkish-tokenizer")

ids = tokenizer.encode("Merhaba, ben yapay zekayım!")
print(ids)
print(tokenizer.decode(ids))
```

Batch encoding with padding:

```python
batch = tokenizer(
    ["Merhaba dünya", "Türkçe NLP", "Yapay zeka harika"],
    padding=True,
    truncation=True,
    max_length=100,
    return_tensors="pt",   # needs torch
)
print(batch["input_ids"].shape)
```

To use the files in this repository directly, clone it and pass the folder path to `from_pretrained`.

## Why a small vocabulary

A small vocabulary keeps the embedding table and output layer small, which matters most for small models. The cost is
that rare words are split into more pieces.

## Limitations

- **Small vocabulary.** Rare words and technical terms are split into many pieces.
- **Turkish only.** English and other languages are tokenized poorly.
- **Training data bias.** The tokenizer reflects the style of its web-text training data.
- **No published benchmark.** Compression, coverage and speed have not been measured and published here. Compare it
  with another tokenizer on your own data before relying on it.

## Citation

```bibtex
@software{nacar_mini_turkish_tokenizer,
  title  = {Mini Turkish Tokenizer},
  author = {Nacar, Kaan İlker},
  year   = {2025},
  url    = {https://github.com/kaanilker/Mini-Turkish-Tokenizer},
  note   = {GPL-2.0}
}
```

## Contact

Kaan İlker Nacar · [GitHub](https://github.com/kaanilker) · [Hugging Face](https://huggingface.co/kaanilker)

## License

GPL-2.0. See [`LICENSE`](LICENSE).
