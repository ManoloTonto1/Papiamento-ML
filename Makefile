# Run the published Papiamento (Aruba) translators.
#
#   make translate                                    # interactive, detects English or Papiamento
#   make en2pap                                       # interactive: type a sentence, get the translation
#   make en2pap TEXT="The office is closed on Saturday."
#   make pap2en TEXT="E oficina ta cera riba diasabra."
#   make en2pap IN=english.txt OUT=papiamento.txt      # one sentence per line
#   make en2pap TEXT="..." EN2PAP=checkpoints/round2b/final   # use a local checkpoint
#
#   make up                                           # web app in Docker: http://localhost:3000 (translate, rate, review)
#   make review-import                                # dry run: what your answers in the app would change
#   make review-import APPLY=1                        # write them into the data
#
# The first run downloads each model (~2.3 GB) from Hugging Face; later runs use the cache.
# Uses the GPU when one is available.

PYTHON ?= .venv/bin/python
EN2PAP ?= grapeseed-tech/nllb-600m-papiamento-aruba-en2pap
PAP2EN ?= grapeseed-tech/nllb-600m-papiamento-aruba-pap2en
CLI    := HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TQDM_DISABLE=1 $(PYTHON) nmt/translate_cli.py

TEXT ?=
IN   ?=
OUT  ?=

# Input: TEXT if given, else the IN file. Output: OUT file if given, else the terminal.
ifneq ($(TEXT),)
  SRC := printf '%s\n' "$(TEXT)" |
else ifneq ($(IN),)
  IN_ARG := -i $(IN)
endif
OUT_ARG := $(if $(OUT),-o $(OUT))

.PHONY: help translate en2pap pap2en setup test up down review-import

help:
	@sed -n '2,13p' Makefile | sed 's/^# \{0,1\}//'

translate:
	@HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TQDM_DISABLE=1 $(PYTHON) nmt/translate_chat.py --en2pap $(EN2PAP) --pap2en $(PAP2EN)

en2pap:
	@$(SRC) $(CLI) --model $(EN2PAP) --src eng --tgt pap --aruban_spelling $(IN_ARG) $(OUT_ARG)

pap2en:
	@$(SRC) $(CLI) --model $(PAP2EN) --src pap --tgt eng $(IN_ARG) $(OUT_ARG)

# Create the virtualenv and fetch the AB 2018 word lists used by --aruban_spelling.
setup:
	test -x $(PYTHON) || python3 -m venv .venv
	$(PYTHON) -m pip install -q -r requirements.txt
	test -d data/raw/arubagov33 || git clone --depth 1 https://github.com/ARUBAGOV33/papiamento data/raw/arubagov33

test:
	$(PYTHON) -m unittest tests/test_education.py

up:
	mkdir -p review/answers
	docker compose up --build -d
	@echo "open http://localhost:3000  (logs: docker compose logs -f web translator)"

down:
	docker compose down

APPLY ?=
review-import:
	$(PYTHON) nmt/import_reviews.py --review_dir review/answers $(if $(APPLY),--apply,)
