# Dataset & Gold Entity Annotation Guide

## Source Dataset
- **Hugging Face Dataset**: `batubayk/TR-News` (Turkish news corpus with title, abstract, content, and topic labels)
- **Selected Categories (5 balanced classes)**:
  - `ekonomi` (`Ekonomi`, `ekonomi`)
  - `spor` (`Spor`, `spor`)
  - `saglik` (`Sağlık`)
  - `teknoloji` (`Teknoloji`, `bilim_ve_teknoloji`)
  - `kultur_sanat` (`Sanat`, `Kültür-Sanat`)

## Splits
- `tr_news_train_500.csv`: 500 training articles (100 per class) from the HF `train` split, used exclusively for the classical ML baseline (`TF-IDF + LogisticRegression`, `BoW + LogisticRegression`).
- `tr_news_dev_15_gold.csv`: 15 development articles (3 per class) from the HF `validation` split, used for prompt development and few-shot demonstrations (never evaluated in test metrics).
- `tr_news_test_120_gold.csv`: 120 evaluation articles (24 per class, 280 total gold named entities) from the HF `test` split, filtered to clean cased Turkish news snippets (`120 <= len(text) <= 550` characters).

## Manual Gold Entity Annotation Rules
Because `batubayk/TR-News` includes only topic labels and no NER spans, all 120 test articles (and 15 dev articles) were manually annotated with named entities under the following rules:
1. **Included Entity Types**: Only **Person (PER)**, **Organization (ORG)** (companies, sports clubs, ministries, agencies, universities, media outlets, associations), and **Location (LOC)** (countries, cities, districts, regions, named stadiums/landmarks).
2. **Base Nominative Form**: Turkish inflectional suffixes attached via apostrophes or case endings (e.g., `Fenerbahçe'nin`, `İstanbul'da`, `Mardin'in`) are stripped to the canonical nominative surface form (`Fenerbahçe`, `İstanbul`, `Mardin`).
3. **Excluded Items**: Software/hardware products and apps (`iPhone`, `Chrome`, `Android`, `WhatsApp`, `Kindle`), diseases (`Ebola`, `sıtma`), sporting tournaments/events (`Euroleague`, `Olimpiyat Oyunları`), works of art/awards (`Oscar`, `Afife Tiyatro Ödülleri`), currencies, dates, and bare demonyms (`Hollandalı`, `İngiliz`) are excluded.
4. **Acronyms**: When an acronym appears immediately after a full organization name in parentheses (e.g., `Birleşmiş Milletler (BM)`), the canonical full name is recorded in gold.

## Turkish Entity Matching Rules
- **Turkish-Safe Lowercasing (`turkish_lower`)**: Python's built-in `str.lower()` maps `'İ'` to `'i\u0307'` (combining dot) and `'I'` to `'i'` instead of `'ı'`. Therefore, `text.replace('İ', 'i').replace('I', 'ı').lower()` is applied before all comparisons, along with apostrophe suffix stripping.
- **Exact Match**: Predicted and gold entities match iff their normalized strings are identical.
- **Partial Match**: Predicted and gold entities match greedily (1-to-1) if normalized strings are identical, one is a substring of the other (length >= 3), or token Jaccard/overlap >= 0.5.
