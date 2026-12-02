#
# This is the makefile for installing PERMON <https://permon.vsb.cz/>.
#

ALL: permon-all
all: permon-all
LOCDIR = .
DIRS   = src include

# Include the rest of makefiles
include lib/permon/conf/permon_variables
include lib/permon/conf/permon_rules
include lib/permon/conf/permon_test

OMAKE_SELF = $(OMAKE) -f makefile

cleanbin:
	-@${RM} ${PERMON_DIR}/${PETSC_ARCH}/bin/*

clean:: allclean

.PHONY: ALL all cleanbin clean

# redirects for gmakefile targets from older version of gmake
% :
	+@$(OMAKE) -f gmakefile --no-print-directory $@
