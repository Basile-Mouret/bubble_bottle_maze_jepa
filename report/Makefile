TYPST=typst 
FILENAME = report

$(FILENAME).pdf : $(FILENAME).typ chapters/*
	$(TYPST) compile $(FILENAME).typ $@

clean: 
	@rm -f $(FILENAME).pdf 
