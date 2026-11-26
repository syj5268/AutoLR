#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "feasibilityjump.hh"

extern "C"
{
    void *fj_create(int seed, int verbosity, double weight_update_decay,
                    int weight_update_mode, double gamma, double m_cap)
    {
        void *mem = ::operator new(sizeof(FeasibilityJumpSolver));
        std::memset(mem, 0, sizeof(FeasibilityJumpSolver));
        return new (mem) FeasibilityJumpSolver(seed, verbosity, weight_update_decay,
                                               weight_update_mode, gamma, m_cap);
    }

    int fj_add_var(void *solver, int vartype, double lb, double ub, double obj_coeff)
    {
        return static_cast<FeasibilityJumpSolver *>(solver)->addVar(
            static_cast<VarType>(vartype), lb, ub, obj_coeff);
    }

    int fj_add_constraint(void *solver, int sense, double rhs, int num_coeffs,
                          int *var_idxs, double *coeffs, int relax_continuous,
                          double init_weight)
    {
        return static_cast<FeasibilityJumpSolver *>(solver)->addConstraint(
            static_cast<RowType>(sense), rhs, num_coeffs, var_idxs, coeffs,
            relax_continuous, init_weight);
    }

    void fj_get_stats(void *solver, long long *n_bumps, long long *n_weight_rescales,
                      long long *n_reports_rejected)
    {
        auto *s = static_cast<FeasibilityJumpSolver *>(solver);
        if (n_bumps)
            *n_bumps = static_cast<long long>(s->getNBumps());
        if (n_weight_rescales)
            *n_weight_rescales = static_cast<long long>(s->getNWeightRescales());
        if (n_reports_rejected)
            *n_reports_rejected = static_cast<long long>(s->getNReportsRejected());
    }

    void fj_set_incumbent(void *solver, double objective_cutoff, double objective_weight)
    {
        auto *s = static_cast<FeasibilityJumpSolver *>(solver);
        s->setObjectiveCutoff(objective_cutoff);
        s->setInitialObjectiveWeight(objective_weight);
    }

    typedef int (*fj_callback_t)(double objective, double *solution, int num_vars,
                                 int total_effort, int effort_since_improvement,
                                 void *user_data);

    void fj_solve(void *solver, double *initial_values, fj_callback_t callback,
                  void *user_data)
    {
        auto *s = static_cast<FeasibilityJumpSolver *>(solver);
        s->solve(
            initial_values,
            [s, callback, user_data](FJStatus status)
            {
                int rc = callback(status.solutionObjectiveValue, status.solution,
                                  status.numVars, status.totalEffort,
                                  status.effortSinceLastImprovement, user_data);
                if ((rc & 2) && status.solution != nullptr)
                    s->rejectLastSolution();
                return (rc & 1) ? CallbackControlFlow::Terminate
                                : CallbackControlFlow::Continue;
            });
    }

    void fj_set_objective_weight_growth(void *solver, int geometric)
    {
        static_cast<FeasibilityJumpSolver *>(solver)->setObjectiveWeightGeometric(geometric != 0);
    }

    void fj_destroy(void *solver)
    {
        auto *s = static_cast<FeasibilityJumpSolver *>(solver);
        s->~FeasibilityJumpSolver();
        ::operator delete(solver);
    }

}
