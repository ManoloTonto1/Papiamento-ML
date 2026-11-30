# Legacy (2022)

The first version of Papiamento-ML: a Keras LSTM encoder–decoder trained from scratch on about 800 English–Papiamento
pairs, following [this tutorial](https://machinelearningmastery.com/develop-neural-machine-translation-system-keras/).
It is kept for reference and is not part of the current toolkit. The 2026 rebuild (fine-tuned NLLB-200, Aruban
spelling, new data) is described in the [main README](../README.md) and [`docs/architecture.md`](../docs/architecture.md).

| File | What it is |
|---|---|
| `src/1_dataCleaner.py` … `src/4_evaluate.py` | The 2022 pipeline: clean `data.txt`, split, train the LSTM, evaluate |
| `src/user_input_test.py` | Translate typed input with `model.h5` |
| `src/datashaver.py`, `src/pdf-to-txt.py` | Helpers for extracting and trimming text |
| `src/upload/`, `package.json` | A small Node.js Firebase uploader |
| `model.h5`, `model.png` | The trained LSTM and its architecture diagram |
| `english-papiamento*.pkl` | Cleaned pairs and splits produced by the pipeline |
| `data.txt`, `test.txt` | The original hand-made pairs. They contain errors and Curaçao spellings, so they are not released as a dataset; `nmt/prepare_own_data.py` still reads them for a legacy comparison metric |
| `papiamento_dictionar.txt`, `papiamento_words.txt`, `vocabulario.txt`, `sample.txt`, `batch1.txt` | Word lists and raw text collected in 2022 |

The scripts use paths relative to the working directory, so run them from this folder, e.g.
`cd legacy && python src/4_evaluate.py`. They need TensorFlow/Keras, which is not in the main `requirements.txt`.
