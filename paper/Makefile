PDF = main.pdf

.PHONY: all clean

all: $(PDF)

$(PDF): main.tex references.bib sections/*.tex figures/*.pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C
	rm -f main.bbl main.run.xml mainNotes.bib
