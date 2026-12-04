#pragma once

#include "permonqppf.h"

typedef struct _p_QPC *QPC;

PERMON_EXTERN PetscClassId QPC_CLASSID;
#define QPC_CLASS_NAME "qpc"

#define QPCType      char *
#define QPCBOX       "box"
#define QPCQUADRATIC "quadratic"

PERMON_EXTERN PetscErrorCode QPCInitializePackage(void);
PERMON_EXTERN PetscErrorCode QPCFinalizePackage(void);

PERMON_EXTERN PetscFunctionList QPCList;
PERMON_EXTERN PetscBool         QPCRegisterAllCalled;
PERMON_EXTERN PetscErrorCode    QPCRegisterAll(void);
PERMON_EXTERN PetscErrorCode    QPCRegister(const char[], PetscErrorCode (*)(QPC));

PERMON_EXTERN PetscErrorCode QPCCreate(MPI_Comm comm, QPC *qpc);
PERMON_EXTERN PetscErrorCode QPCView(QPC, PetscViewer);
PERMON_EXTERN PetscErrorCode QPCViewKKT(QPC, Vec x, PetscReal normb, PetscViewer);
PERMON_EXTERN PetscErrorCode QPCDestroy(QPC *qpc);
PERMON_EXTERN PetscErrorCode QPCSetFromOptions(QPC qpc);
PERMON_EXTERN PetscErrorCode QPCSetUp(QPC qpc);
PERMON_EXTERN PetscErrorCode QPCReset(QPC qpc);

PERMON_EXTERN PetscErrorCode QPCSetType(QPC qpc, const QPCType type);
PERMON_EXTERN PetscErrorCode QPCSetIS(QPC, IS is);

PERMON_EXTERN PetscErrorCode QPCGetType(QPC qpc, const QPCType *type);
PERMON_EXTERN PetscErrorCode QPCGetIS(QPC, IS *is);

PERMON_EXTERN PetscErrorCode QPCGetSubvector(QPC, Vec x, Vec *xc);
PERMON_EXTERN PetscErrorCode QPCRestoreSubvector(QPC, Vec x, Vec *xc);

PERMON_EXTERN PetscErrorCode QPCGetConstraintFunction(QPC, Vec x, Vec *vals);
PERMON_EXTERN PetscErrorCode QPCRestoreConstraintFunction(QPC, Vec x, Vec *vals);

PERMON_EXTERN PetscErrorCode QPCGetBlockSize(QPC, PetscInt *bs);
PERMON_EXTERN PetscErrorCode QPCIsLinear(QPC, PetscBool *linear);
PERMON_EXTERN PetscErrorCode QPCIsSubsymmetric(QPC, PetscBool *subsym);
PERMON_EXTERN PetscErrorCode QPCGetNumberOfConstraints(QPC, PetscInt *num);

PERMON_EXTERN PetscErrorCode QPCProject(QPC, Vec x, Vec Px);
PERMON_EXTERN PetscErrorCode QPCGrads(QPC, Vec x, Vec g, Vec gf, Vec gc);
PERMON_EXTERN PetscErrorCode QPCGradReduced(QPC qpc, Vec x, Vec gf, PetscReal alpha, Vec gr);
PERMON_EXTERN PetscErrorCode QPCFeas(QPC, Vec x, Vec d, PetscReal *alpha);
PERMON_EXTERN PetscErrorCode QPCDuplicate(QPC, QPC *);
PERMON_EXTERN PetscErrorCode QPCFilter(QPC, PetscReal);
PERMON_EXTERN PetscErrorCode QPCShift(QPC, Vec);
PERMON_EXTERN PetscErrorCode QPCScale(QPC, PetscScalar);
PERMON_EXTERN PetscErrorCode QPCAddLagrangianGradient(QPC, Vec, Vec, char[], size_t, PetscBool *);
PERMON_EXTERN PetscErrorCode QPCComputeMultipliers(QPC, Vec, Vec);
PERMON_EXTERN PetscErrorCode QPCMultipliersValid(QPC, PetscBool *);
PERMON_EXTERN PetscErrorCode QPCScaleMultipliers(QPC, QPC, PetscScalar, PetscScalar);
PERMON_EXTERN PetscErrorCode QPCSupportFunction(QPC, Vec, PetscReal *);

/* BOX */
PERMON_EXTERN PetscErrorCode QPCCreateBox(MPI_Comm comm, IS is, Vec lb, Vec ub, QPC *qpc);
PERMON_EXTERN PetscErrorCode QPCBoxSet(QPC qpc, Vec lb, Vec ub);
PERMON_EXTERN PetscErrorCode QPCBoxGet(QPC qpc, Vec *lb, Vec *ub);
PERMON_EXTERN PetscErrorCode QPCBoxGetMultipliers(QPC qpc, Vec *llb, Vec *lub);

/* QUADRATIC */
PERMON_EXTERN PetscErrorCode QPCCreateQuadratic(MPI_Comm comm, IS is, Vec r, QPC *qpc);
PERMON_EXTERN PetscErrorCode QPCQuadraticSet(QPC qpc, Vec r);
PERMON_EXTERN PetscErrorCode QPCQuadraticGet(QPC qpc, Vec *r);
PERMON_EXTERN PetscErrorCode QPCQuadraticSetCenter(QPC, Vec);
PERMON_EXTERN PetscErrorCode QPCQuadraticGetCenter(QPC, Vec *);
PERMON_EXTERN PetscErrorCode QPCQuadraticGetMultipliers(QPC qpc, Vec *l);
