#include <permon/private/qpcimpl.h>

PERMON_EXTERN PetscErrorCode QPCCreate_Box(QPC);
PERMON_EXTERN PetscErrorCode QPCCreate_Quadratic(QPC);

/*
   Contains the list of registered Create routines of all QPC types
*/
PetscFunctionList QPCList              = 0;
PetscBool         QPCRegisterAllCalled = PETSC_FALSE;

PetscErrorCode QPCRegisterAll(void)
{
  PetscFunctionBegin;
  QPCRegisterAllCalled = PETSC_TRUE;
  PetscCall(QPCRegister(QPCBOX, QPCCreate_Box));
  PetscCall(QPCRegister(QPCQUADRATIC, QPCCreate_Quadratic));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCRegister(const char sname[], PetscErrorCode (*function)(QPC))
{
  PetscFunctionBegin;
  PetscCall(PetscFunctionListAdd(&QPCList, sname, function));
  PetscFunctionReturn(PETSC_SUCCESS);
}
