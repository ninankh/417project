#include <stdio.h>
#include "hocdec.h"
#define IMPORT extern __declspec(dllimport)
IMPORT int nrnmpi_myid, nrn_nobanner_;

extern "C" void _kv_reg();
extern "C" void _na_reg();
extern "C" void _NMDA_reg();

extern "C" void modl_reg(){
	//nrn_mswindll_stdio(stdin, stdout, stderr);
    if (!nrn_nobanner_) if (nrnmpi_myid < 1) {
	fprintf(stderr, "Additional mechanisms from files\n");

fprintf(stderr," kv.mod");
fprintf(stderr," na.mod");
fprintf(stderr," NMDA.mod");
fprintf(stderr, "\n");
    }
_kv_reg();
_na_reg();
_NMDA_reg();
}
