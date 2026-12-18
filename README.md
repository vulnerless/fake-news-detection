# Fake News Detection

A model that reads a news article and says if it is fake or real.
TF-IDF turns the text into numbers, logistic regression classifies it.

## Dataset

[ErfanMoosaviMonazzah/fake-news-detection-dataset-English](https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English)
— 38,267 English news articles. 0 = fake, 1 = real.

Too big for GitHub, so download it first:

```bash
mkdir -p data figures
BASE=https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English/resolve/main
for f in train.tsv test.tsv; do curl -sL -o "data/$f" "$BASE/$f"; done
```

## Run

```bash
pip install -r requirements.txt
python3 train.py
python3 predict.py "paste a headline and article text here"
```

## Method

Title and article text are joined, then TF-IDF turns each article into 20,000
numbers. Logistic regression trains on 30,000 articles and is tested on 8,267
unseen ones.

The `subject` column is not used: each subject belongs to only one label, so a
model that could see it would score almost 100% without reading the article.

## Results

Accuracy: **98.27%**, precision and recall 0.98–0.99 for both classes.

![Confusion matrix](figures/confusion_matrix.png)
![Top words](figures/top_words.png)

## What the model really learned

The second figure shows which words carry the most weight. The top "real"
words are `reuters`, `told reuters` and the weekday names — Reuters writing
habits, not proof that a story is true. The top "fake" words are `video`,
`featured image` and `watch` — the formatting habits of the blogs the fake
articles came from.

So the 98% mostly measures whether an article was written by a news agency or
by a political blog. The model never checks any claim.

## Limitations

- English only, nearly all US politics from 2016–2017.
- Labels say where an article was published, not whether a claim was checked.
- Equal numbers of fake and real in the test set; real fake news is much rarer,
  so precision would be lower in practice.
- A well written false article from a mainstream looking source would probably
  be classified as real.
