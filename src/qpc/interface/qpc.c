#include <permon/private/qpcimpl.h>

PetscClassId QPC_CLASSID;

/*@
QPCCreate - create qpc instance

Parameters:
+ comm - MPI comm
- qpc_out - pointer to created QPC

Level: beginner
@*/
PetscErrorCode QPCCreate(MPI_Comm comm, QPC *qpc_new)
{
  QPC qpc;

  PetscFunctionBegin;
  PetscAssertPointer(qpc_new, 2);
  *qpc_new = 0;
  PetscCall(QPCInitializePackage());

  PetscCall(PetscHeaderCreate(qpc, QPC_CLASSID, "QPC", "Quadratic Programming Constraints", "QPC", comm, QPCDestroy, QPCView));

  qpc->lambdawork = NULL;
  qpc->is         = NULL;
  /* TODO QPCSetFromOptions */
  qpc->astol       = 10 * PETSC_MACHINE_EPSILON;
  qpc->setupcalled = PETSC_FALSE; /* the setup was not called yet */

  *qpc_new = qpc;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCSetUp(QPC qpc)
{
  PermonTracedFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);

  /* if the setup was already called, then ignore this calling */
  if (qpc->setupcalled) PetscFunctionReturn(PETSC_SUCCESS);

  PermonTraceBegin;

  /* prepare lambdawork vector based on the layout of given constraint data */
  /* this method is independent on layout of IS (so it is the same for IS=null) */
  PetscUseTypeMethod(qpc, setup);

  if (qpc->is) {
    /* IS is given */
    // TODO verify: layout of IS == layout of constraint function data
  }

  /* set values of working vectors */
  PetscCall(VecSet(qpc->lambdawork, 0.0));

  /* the setup was now called, do not call it again */
  qpc->setupcalled = PETSC_TRUE;
  PetscFunctionReturnI(PETSC_SUCCESS);
}

PetscErrorCode QPCReset(QPC qpc)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscCall(VecDestroy(&qpc->lambdawork));
  PetscCall(ISDestroy(&qpc->is));
  PetscTryTypeMethod(qpc, reset);
  qpc->setupcalled = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
   QPCView - Print information about the QPC.

   Collective on QPC

   Input Parameters:
+  qpc    - the QPC
-  viewer - visualization context

  Level: beginner

.seealso QPView()
@*/
PetscErrorCode QPCView(QPC qpc, PetscViewer viewer)
{
  PetscInt  nmb_of_constraints;
  PetscInt  block_size;
  PetscBool islinear, issubsymmetric, isascii;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (!viewer) PetscCall(PetscViewerASCIIGetStdout(PetscObjectComm((PetscObject)qpc), &viewer));
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 2);
  PetscCheckSameComm(qpc, 1, viewer, 2);
  PetscCall(PetscObjectPrintClassNamePrefixType((PetscObject)qpc, viewer));

  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    /* get and view general properties of QPC */
    PetscCall(PetscViewerASCIIPushTab(viewer));

    /* linearity */
    PetscCall(QPCIsLinear(qpc, &islinear));
    if (islinear) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "linear: yes\n"));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "linear: no\n"));
    }

    /* subsymmetricity */
    PetscCall(QPCIsSubsymmetric(qpc, &issubsymmetric));
    if (issubsymmetric) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "subsymmetric: yes\n"));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "subsymmetric: no\n"));
    }

    /* get block size */
    PetscCall(QPCGetBlockSize(qpc, &block_size));
    PetscCall(PetscViewerASCIIPrintf(viewer, "block size: %" PetscInt_FMT "\n", block_size));

    /* get number of constraints */
    PetscCall(QPCGetNumberOfConstraints(qpc, &nmb_of_constraints));
    PetscCall(PetscViewerASCIIPrintf(viewer, "nmb of constraints: %" PetscInt_FMT "\n", nmb_of_constraints));

    /* print IS */
    PetscCall(PetscViewerASCIIPrintf(viewer, "index set:\n"));
    PetscCall(PetscViewerASCIIPushTab(viewer));
    if (qpc->is) {
      PetscCall(ISView(qpc->is, viewer));
      // TODO: make ISViewBlock to view IS in blocks
      // PetscCall(ISViewBlock(qpc->is,viewer,block_size));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "not present; all components are constrained or QPC is composite\n"));
    }

    PetscCall(PetscViewerASCIIPopTab(viewer));

    if (*qpc->ops->view) {
      PetscUseTypeMethod(qpc, view, viewer);
    } else {
      const QPCType type;
      PetscCall(QPCGetType(qpc, &type));
      PetscCall(PetscInfo(qpc, "Warning: QPCView not implemented yet for type %s\n", type));
    }
    PetscCall(PetscViewerASCIIPopTab(viewer));
  } else PetscTryTypeMethod(qpc, view, viewer);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
   QPCViewKKT - Print information about the QPC KKT conditions.

   Collective on QPC

   Input Parameters:
+  qpc    - the QPC
-  viewer - visualization context

  Level: beginner

.seealso QPViewKKT()
@*/
PetscErrorCode QPCViewKKT(QPC qpc, Vec x, PetscReal normb, PetscViewer viewer)
{
  Vec x_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidLogicalCollectiveReal(qpc, normb, 3);
  if (!viewer) PetscCall(PetscViewerASCIIGetStdout(PetscObjectComm((PetscObject)qpc), &viewer));
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 4);
  PetscCheckSameComm(qpc, 1, viewer, 4);

  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscUseTypeMethod(qpc, viewkkt, x_sub, normb, viewer);
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCDestroy - destroy qpc instance

Parameters:
. qpc_out - pointer of QPC to destroy

Level: beginner
@*/
PetscErrorCode QPCDestroy(QPC *qpc)
{
  PetscFunctionBegin;
  if (!*qpc) PetscFunctionReturn(PETSC_SUCCESS);
  PetscValidHeaderSpecific((*qpc), QPC_CLASSID, 1);
  if (--((PetscObject)(*qpc))->refct > 0) {
    *qpc = 0;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(QPCReset(*qpc));

  PetscTryTypeMethod((*qpc), destroy);

  PetscCall(PetscFree((*qpc)->data));
  PetscCall(PetscHeaderDestroy(qpc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCSetType - set type of constraint

Parameters:
+ qpc - instance of QPC
- type - type of constraint

Level: beginner
@*/
PetscErrorCode QPCSetType(QPC qpc, const QPCType type)
{
  PetscErrorCode (*create)(QPC);
  PetscBool issame;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(type, 2);

  PetscCall(PetscObjectTypeCompare((PetscObject)qpc, type, &issame));
  if (issame) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(PetscFunctionListFind(QPCList, type, &create));
  PetscCheck(create, PETSC_COMM_SELF, PETSC_ERR_ARG_UNKNOWN_TYPE, "Unable to find requested QPC type %s", type);

  /* Destroy the pre-existing private QPC context */
  PetscTryTypeMethod(qpc, destroy);

  /* Reinitialize function pointers in QPCOps structure */
  PetscCall(PetscMemzero(qpc->ops, sizeof(struct _QPCOps)));

  qpc->setupcalled = PETSC_FALSE;

  PetscCall((*create)(qpc));
  PetscCall(PetscObjectChangeTypeName((PetscObject)qpc, type));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCGetType - get the type of the constraint

Parameters:
+ qpc - QPC
- type - pointer of returning type

Level: beginner
@*/
PetscErrorCode QPCGetType(QPC qpc, const QPCType *type)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(type, 2);
  *type = ((PetscObject)qpc)->type_name;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCSetIS(QPC qpc, IS is)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (is) {
    PetscValidHeaderSpecific(is, IS_CLASSID, 2);
    PetscCheckSameComm(qpc, 1, is, 2);
    PetscCall(PetscObjectReference((PetscObject)is));
  }
  PetscCall(ISDestroy(&qpc->is));
  qpc->is = is;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCGetIS(QPC qpc, IS *is)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(is, 2);
  *is = qpc->is;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCGetBlockSize - get the number of constrained unknowns by each constraint, depends on the type of constraint

Parameters:
+ qpc - QPC instance
- bs - pointer to returning block size

Level: intermediate
@*/
PetscErrorCode QPCGetBlockSize(QPC qpc, PetscInt *bs)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(bs, 2);
  PetscUseTypeMethod(qpc, getblocksize, bs);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCIsLinear - returns the boolean function of linear property of the QPC type; this property is used in MPRGP and MPGP algorithms

Parameters:
+ qpc - QPC instance
- linear - return value

Level: intermediate
@*/
PetscErrorCode QPCIsLinear(QPC qpc, PetscBool *linear)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(linear, 2);
  if (!qpc->ops->islinear) {
    /* default value */
    *linear = PETSC_FALSE;
  } else {
    PetscUseTypeMethod(qpc, islinear, linear);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCIsSubsymmetric - returns the boolean function of subsymmetricity property of the QPC type; this property is used in MPRGP and MPGP algorithms

Parameters:
+ qpc - QPC instance
- subsym - return value

Level: intermediate
@*/
PetscErrorCode QPCIsSubsymmetric(QPC qpc, PetscBool *subsym)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(subsym, 2);
  if (!qpc->ops->issubsymmetric) {
    /* default value */
    *subsym = PETSC_FALSE;
  } else {
    PetscUseTypeMethod(qpc, issubsymmetric, subsym);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCGetNumberOfConstraints - get the number of constraints

Parameters:
+ qpc - QPC instance
- num - pointer to returning number

Level: intermediate
@*/
PetscErrorCode QPCGetNumberOfConstraints(QPC qpc, PetscInt *num)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(num, 2);

  PetscUseTypeMethod(qpc, getnumberofconstraints, num);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCGetConstraintFunction - get the function value of constraint functions, afterwards call QPCRestoreConstraintFunction

Parameters:
+ qpc - QPC instance
. x - vector of variables
- hx - pointer to returning values hx = h(x)

Level: developer
@*/
PetscErrorCode QPCGetConstraintFunction(QPC qpc, Vec x, Vec *hx)
{
  Vec x_sub, hx_type;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscAssertPointer(hx, 3);

  /* verify if there is a corresponding function of QPC type */
  PetscCheck(qpc->ops->getconstraintfunction, PetscObjectComm((PetscObject)qpc), PETSC_ERR_SUP, "QPC type %s", ((PetscObject)qpc)->type_name);

  /* set up QPC (if not already set) */
  PetscCall(QPCSetUp(qpc));

  /* get the sub vector of variables, copy them to xcwork */
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));

  /* call corresponding function of QPC type */
  PetscUseTypeMethod(qpc, getconstraintfunction, x_sub, &hx_type);

  /* hx has the same layout as lambda, in lambdawork I have computed constraint function values */
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));

  *hx = hx_type;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCRestoreConstraintFunction - restore function values, has to be called after QPCGetConstraintFunction

Parameters:
+ qpc - QPC instance
- hx - pointer to returning values

Level: developer
@*/
PetscErrorCode QPCRestoreConstraintFunction(QPC qpc, Vec x, Vec *hx)
{
  PetscInt bs;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscAssertPointer(hx, 3);

  /* get block size */
  PetscCall(QPCGetBlockSize(qpc, &bs));

  PetscTryTypeMethod(qpc, restoreconstraintfunction, x, hx);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCGetSubvector(QPC qpc, Vec x, Vec *xc)
{
  Vec xc_out;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscAssertPointer(xc, 3);
  PetscCall(QPCSetUp(qpc));

  if (qpc->is) {
    /* IS is present, scatter the vector subject to IS */
    PetscCall(VecGetSubVector(x, qpc->is, &xc_out));
  } else {
    /* IS is not present, return whole vector of variables */
    xc_out = x;
    PetscCall(PetscObjectReference((PetscObject)x));
  }

  *xc = xc_out;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCRestoreSubvector(QPC qpc, Vec x, Vec *xc)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscAssertPointer(xc, 3);

  if (qpc->is) {
    PetscCall(VecRestoreSubVector(x, qpc->is, xc));
  } else {
    PetscCall(VecDestroy(xc));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCProject - project the input vector to feasible set

Parameters:
+ qpc - QPC instance
. x - vector of variables
- Px - vector, if NULL then projecting qpc->x

Level: developer
@*/
PetscErrorCode QPCProject(QPC qpc, Vec x, Vec Px)
{
  Vec x_sub, Px_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(Px, VEC_CLASSID, 3);
  PetscCheck(qpc->ops->project, PetscObjectComm((PetscObject)qpc), PETSC_ERR_SUP, "QPC type %s", ((PetscObject)qpc)->type_name);
  PetscCall(QPCSetUp(qpc));

  /* at first, copy the values of x to be sure that also unconstrained components will be set */
  if (x != Px) PetscCall(VecCopy(x, Px));

  /* get the subvectors to send them to appropriate QPC type function */
  PetscCall(QPCGetSubvector(qpc, Px, &Px_sub));
  if (x == Px) x_sub = Px_sub;
  else PetscCall(QPCGetSubvector(qpc, x, &x_sub));

  /* make projection */
  PetscUseTypeMethod(qpc, project, x_sub, Px_sub);

  /* restore subvectors */
  if (x != Px) PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, Px, &Px_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCFeas - compute maximum step-size

Parameters:
+ qpc - QPC instance
. d - minus value of direction
- alpha - pointer to return value

Level: developer
@*/
PetscErrorCode QPCFeas(QPC qpc, Vec x, Vec d, PetscReal *alpha)
{
  Vec       x_sub, d_sub;
  PetscReal alpha_temp;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(d, VEC_CLASSID, 3);
  PetscAssertPointer(alpha, 4);
  PetscCheck(qpc->ops->feas, PetscObjectComm((PetscObject)qpc), PETSC_ERR_SUP, "QPC type %s", ((PetscObject)qpc)->type_name);

  /* scatter the gradients */
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscCall(QPCGetSubvector(qpc, d, &d_sub));

  /* compute largest step-size for the given QPC type */
  PetscUseTypeMethod(qpc, feas, x_sub, d_sub, &alpha_temp);
  PetscCallMPI(MPI_Allreduce(&alpha_temp, alpha, 1, MPIU_REAL, MPIU_MIN, PetscObjectComm((PetscObject)qpc)));

  /* restore the gradients */
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, d, &d_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCGrads - compute free and chopped gradient

Parameters:
+ qpc - QPC instance
. g  - gradient
. gf - free gradient
- gc - chopped gradient

Level: developer
@*/
PetscErrorCode QPCGrads(QPC qpc, Vec x, Vec g, Vec gf, Vec gc)
{
  Vec g_sub, gf_sub, gc_sub, x_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(g, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(gf, VEC_CLASSID, 4);
  PetscValidHeaderSpecific(gc, VEC_CLASSID, 5);

  /* initial values */
  PetscCall(VecCopy(g, gf));
  PetscCall(VecSet(gc, 0.0));

  /* scatter the gradients */
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscCall(QPCGetSubvector(qpc, g, &g_sub));
  PetscCall(QPCGetSubvector(qpc, gf, &gf_sub));
  PetscCall(QPCGetSubvector(qpc, gc, &gc_sub));

  PetscUseTypeMethod(qpc, grads, x_sub, g_sub, gf_sub, gc_sub);

  /* restore the gradients */
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, g, &g_sub));
  PetscCall(QPCRestoreSubvector(qpc, gf, &gf_sub));
  PetscCall(QPCRestoreSubvector(qpc, gc, &gc_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCGradReduced - compute reduced free gradient

  Given the step size alpha, the reduce free gradient is defined component wise such that
  x + alpha*gr is a step in the direction of gf if it doesn't violate constraint, otherwise it is gf component shortened
  so that the component of x + alpha*gr will be in active set. E.g., with only lower bound constraint gr=min(gf,(x-lb)/alpha).

  Input Parameters:
  + qpc   - QPC instance
  . x     - solution vector
  . gf    - free gradient
  - alpha - step length

  Output Parameters:
  . gr  -  reduced free gradient

  Level: developer
@*/
PetscErrorCode QPCGradReduced(QPC qpc, Vec x, Vec gf, PetscReal alpha, Vec gr)
{
  Vec gf_sub, gr_sub, x_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(gf, VEC_CLASSID, 3);
  PetscValidLogicalCollectiveScalar(x, alpha, 4);
  PetscValidHeaderSpecific(gr, VEC_CLASSID, 5);

  /* initial values */
  PetscCall(VecCopy(gf, gr));

  /* scatter the gradients */
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscCall(QPCGetSubvector(qpc, gf, &gf_sub));
  PetscCall(QPCGetSubvector(qpc, gr, &gr_sub));

  PetscUseTypeMethod(qpc, gradreduced, x_sub, gf_sub, alpha, gr_sub);

  /* restore the gradients */
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, gf, &gf_sub));
  PetscCall(QPCRestoreSubvector(qpc, gr, &gr_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCDuplicate - Duplicates a `QPC` object with deep-copied constraint data and fresh invalidated multipliers.

  Collective

  Input Parameter:
. qpc - the `QPC` to duplicate

  Output Parameter:
. newqpc - pointer to the duplicated `QPC`

  Level: developer

.seealso: `QPCCreate()`, `QPCDestroy()`
@*/
PetscErrorCode QPCDuplicate(QPC qpc, QPC *newqpc)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(newqpc, 2);
  PetscUseTypeMethod(qpc, duplicate, newqpc);
  (*newqpc)->astol = qpc->astol;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCFilter - Filters small constraint boundary values (sets values with magnitude <= tol to zero).

  Collective

  Input Parameters:
+ qpc - the `QPC`
- tol - filter tolerance

  Level: developer

.seealso: `VecFilter()`
@*/
PetscErrorCode QPCFilter(QPC qpc, PetscReal tol)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidLogicalCollectiveReal(qpc, tol, 2);
  PetscTryTypeMethod(qpc, filter, tol);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCShift - Shifts the constraint feasible set by subtracting `shift` (for variable substitution $x = \bar{x} + \text{shift}$).

  Collective

  Input Parameters:
+ qpc   - the `QPC`
- shift - shift vector in the full variable space

  Level: developer

.seealso: `QPTHomogenizeEq()`, `QPCScale()`
@*/
PetscErrorCode QPCShift(QPC qpc, Vec shift)
{
  Vec shift_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(shift, VEC_CLASSID, 2);
  PetscCheckSameComm(qpc, 1, shift, 2);
  PetscCall(QPCGetSubvector(qpc, shift, &shift_sub));
  PetscUseTypeMethod(qpc, shift, shift_sub);
  PetscCall(QPCRestoreSubvector(qpc, shift, &shift_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCScale - Scales the constraint feasible set for variable scaling $x_{\text{new}} = \text{scale} \cdot x$.

  Collective

  Input Parameters:
+ qpc   - the `QPC`
- scale - scaling factor

  Level: developer

.seealso: `QPTScaleObjectiveByScalar()`, `QPCScaleMultipliers()`
@*/
PetscErrorCode QPCScale(QPC qpc, PetscScalar scale)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidLogicalCollectiveScalar(qpc, scale, 2);
  PetscUseTypeMethod(qpc, scale, scale);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCAddLagrangianGradient - Adds the constraint multiplier contribution $(\nabla h(x))^T \lambda$ to the Lagrangian gradient `r`.

  Collective

  Input Parameters:
+ qpc          - the `QPC`
. x            - primal variable vector
- kkt_name_len - buffer length of `kkt_name` (ignored if `kkt_name` is `NULL`)

  Input/Output Parameters:
+ r        - Lagrangian gradient vector updated in-place when multipliers are valid
- kkt_name - optional string buffer to append the symbolic constraint term name (may be `NULL`)

  Output Parameter:
. avail - `PETSC_TRUE` if multipliers were valid and added to `r`, `PETSC_FALSE` otherwise

  Level: developer

.seealso: `QPComputeLagrangianGradient()`, `QPCComputeMultipliers()`
@*/
PetscErrorCode QPCAddLagrangianGradient(QPC qpc, Vec x, Vec r, char kkt_name[], size_t kkt_name_len, PetscBool *avail)
{
  Vec x_sub, r_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(r, VEC_CLASSID, 3);
  PetscAssertPointer(avail, 6);
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscCall(QPCGetSubvector(qpc, r, &r_sub));
  PetscUseTypeMethod(qpc, addlagrangiangradient, x_sub, r_sub, kkt_name, kkt_name_len, avail);
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, r, &r_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCComputeMultipliers - Computes Lagrange multipliers associated with the constraints from primal solution `x` and gradient `g`.

  Collective

  Input Parameters:
+ qpc - the `QPC`
. x   - primal solution vector
- g   - Lagrangian gradient without the `QPC` term (e.g., $A x - b + B_E^T \lambda_E$)

  Level: developer

.seealso: `QPComputeMissingQPCMultipliers()`, `QPCMultipliersValid()`
@*/
PetscErrorCode QPCComputeMultipliers(QPC qpc, Vec x, Vec g)
{
  Vec x_sub, g_sub;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(g, VEC_CLASSID, 3);
  PetscCall(QPCGetSubvector(qpc, x, &x_sub));
  PetscCall(QPCGetSubvector(qpc, g, &g_sub));
  PetscUseTypeMethod(qpc, computemultipliers, x_sub, g_sub);
  PetscCall(QPCRestoreSubvector(qpc, x, &x_sub));
  PetscCall(QPCRestoreSubvector(qpc, g, &g_sub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCMultipliersValid - Checks whether all constraint Lagrange multipliers are currently valid (not invalidated).

  Not Collective

  Input Parameter:
. qpc - the `QPC`

  Output Parameter:
. valid - `PETSC_TRUE` if all constraint multipliers are valid, `PETSC_FALSE` otherwise

  Level: developer

.seealso: `QPCComputeMultipliers()`, `VecIsInvalidated()`
@*/
PetscErrorCode QPCMultipliersValid(QPC qpc, PetscBool *valid)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(valid, 2);
  if (!qpc->ops->multipliersvalid) {
    *valid = PETSC_TRUE;
  } else {
    PetscUseTypeMethod(qpc, multipliersvalid, valid);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCScaleMultipliers - Copies Lagrange multipliers from `src` to `dst` and rescales them after `QPTScaleObjectiveByScalar()`.

  Collective

  Input Parameters:
+ src     - source (scaled child) `QPC`
. dst     - destination (unscaled parent) `QPC`
. scale_A - Hessian scaling factor
- scale_b - right-hand side scaling factor

  Level: developer

.seealso: `QPTScaleObjectiveByScalar()`, `QPCScale()`
@*/
PetscErrorCode QPCScaleMultipliers(QPC src, QPC dst, PetscScalar scale_A, PetscScalar scale_b)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(src, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(dst, QPC_CLASSID, 2);
  PetscCheckSameTypeAndComm(src, 1, dst, 2);
  PetscValidLogicalCollectiveScalar(src, scale_A, 3);
  PetscValidLogicalCollectiveScalar(src, scale_b, 4);
  PetscUseTypeMethod(src, scalemultipliers, dst, scale_A, scale_b);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCSupportFunction - Evaluates the support function $\sigma_\Lambda(v) = \sup_{x \in \Lambda} x^T v$ of the feasible set $\Lambda$ represented by `qpc`.

  Collective

  Input Parameters:
+ qpc - the `QPC`
- v   - dual-space vector at which to evaluate the support function

  Output Parameter:
. val - value of the support function (`PETSC_INFINITY` if unbounded above)

  Level: developer

.seealso: `QPSetDualQPC()`, `QPComputeObjective()`
@*/
PetscErrorCode QPCSupportFunction(QPC qpc, Vec v, PetscReal *val)
{
  Vec       v_sub;
  PetscReal val_local;
  PetscBool isinf_local, isinf;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(v, VEC_CLASSID, 2);
  PetscAssertPointer(val, 3);
  PetscCheckSameComm(qpc, 1, v, 2);
  PetscCheck(qpc->ops->supportfunction, PetscObjectComm((PetscObject)qpc), PETSC_ERR_SUP, "QPC type %s", ((PetscObject)qpc)->type_name);
  PetscCall(QPCGetSubvector(qpc, v, &v_sub));
  PetscUseTypeMethod(qpc, supportfunction, v_sub, &val_local);
  PetscCall(QPCRestoreSubvector(qpc, v, &v_sub));
  isinf_local = (PetscBool)(val_local >= PETSC_INFINITY);
  PetscCallMPI(MPI_Allreduce(&isinf_local, &isinf, 1, MPI_C_BOOL, MPI_LOR, PetscObjectComm((PetscObject)qpc)));
  if (isinf) *val = PETSC_INFINITY;
  else PetscCallMPI(MPI_Allreduce(&val_local, val, 1, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)qpc)));
  PetscFunctionReturn(PETSC_SUCCESS);
}
