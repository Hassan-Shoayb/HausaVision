ACL_REV = d5adc823ff0f80f98c80405ca0ab66c68e684409
ACL_URL = https://raw.githubusercontent.com/acl-org/acl-style-files/$(ACL_REV)

.PHONY: all clean
all: acl.sty acl_natbib.bst
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex

acl.sty acl_natbib.bst:
	curl --fail --location --output $@.tmp $(ACL_URL)/$@
	mv $@.tmp $@

clean:
	latexmk -c -outdir=build main.tex
