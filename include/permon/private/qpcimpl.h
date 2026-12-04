#pragma once

#include <permonqpc.h>
#include <permon/private/permonimpl.h>

typedef struct _QPCOps *QPCOps;

struct _QPCOps {
  PetscErrorCode (*setup)(QPC);
  PetscErrorCode (*destroy)(QPC);
  PetscErrorCode (*view)(QPC, PetscViewer);
  PetscErrorCode (*viewkkt)(QPC, Vec, PetscReal, PetscViewer);
  PetscErrorCode (*setfromoptions)(QPC, PetscOptionItems);
  PetscErrorCode (*reset)(QPC);
  PetscErrorCode (*getblocksize)(QPC, PetscInt *);
  PetscErrorCode (*islinear)(QPC, PetscBool *);
  PetscErrorCode (*issubsymmetric)(QPC, PetscBool *);
  PetscErrorCode (*getnumberofconstraints)(QPC, PetscInt *);
  PetscErrorCode (*getconstraintfunction)(QPC, Vec, Vec *);
  PetscErrorCode (*restoreconstraintfunction)(QPC, Vec, Vec *);
  PetscErrorCode (*project)(QPC, Vec, Vec);
  PetscErrorCode (*feas)(QPC, Vec, Vec, PetscReal *);
  PetscErrorCode (*grads)(QPC, Vec, Vec, Vec, Vec);
  PetscErrorCode (*gradreduced)(QPC, Vec, Vec, PetscReal, Vec);
  PetscErrorCode (*duplicate)(QPC, QPC *);
  PetscErrorCode (*filter)(QPC, PetscReal);
  PetscErrorCode (*shift)(QPC, Vec);
  PetscErrorCode (*scale)(QPC, PetscScalar);
  PetscErrorCode (*addlagrangiangradient)(QPC, Vec, Vec, char[], size_t, PetscBool *);
  PetscErrorCode (*computemultipliers)(QPC, Vec, Vec);
  PetscErrorCode (*multipliersvalid)(QPC, PetscBool *);
  PetscErrorCode (*scalemultipliers)(QPC, QPC, PetscScalar, PetscScalar);
  PetscErrorCode (*supportfunction)(QPC, Vec, PetscReal *);
};

struct _p_QPC {
  PETSCHEADER(struct _QPCOps);
  Vec       lambdawork;  /* working vector with same layout as blocks of IS  */
  IS        is;          /* index set with indexes corresponding to each constraint */
  PetscReal astol;       /* active set tolerance - used e.g. in grad splitting */
  void     *data;        /* holder for misc stuff associated with a particular constraints type */
  PetscBool setupcalled; /* current state */
};
