# Makefile for Counterpoint arXiv Paper
TEX := tectonic
PDF := counterpoint_paper.pdf
SRC := main.tex
SECTIONS := $(wildcard sections/*.tex)
FIGURES := $(wildcard figures/*.pdf)
BIB := references.bib
PREVIEW_DIR := page_previews

.PHONY: all pdf previews clean

all: pdf previews

pdf: $(PDF)

$(PDF): $(SRC) $(SECTIONS) $(FIGURES) $(BIB)
	$(TEX) $(SRC) -k --keep-logs --outdir .
	@mv -f main.pdf $(PDF)

previews: $(PDF)
	@rm -rf $(PREVIEW_DIR)
	@mkdir -p $(PREVIEW_DIR)
	pdftoppm -png -r 150 $(PDF) $(PREVIEW_DIR)/page
	@ls -1 $(PREVIEW_DIR)/page*.png

clean:
	rm -f main.pdf main.log main.aux main.bbl main.blg main.out $(PDF)
	rm -rf $(PREVIEW_DIR)
