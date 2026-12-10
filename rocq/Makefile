.PHONY: all clean check

all: Makefile.rocq
	$(MAKE) -f Makefile.rocq

Makefile.rocq: _CoqProject
	rocq makefile -f _CoqProject -o Makefile.rocq

check: all
	rocq check -Q src Ultrafine Ultrafine.BlurCore Ultrafine.Semiorder Ultrafine.PhaseTransition Ultrafine.AxiomCheck

clean:
	if [ -f Makefile.rocq ]; then $(MAKE) -f Makefile.rocq clean; fi
	rm -f Makefile.rocq Makefile.rocq.conf .Makefile.rocq.d
