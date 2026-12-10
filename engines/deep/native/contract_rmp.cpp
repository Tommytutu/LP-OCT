// Persistent Gurobi RMP for a D3-contracted D4/D5 junction tree.
// Two/four blocks retain the complete ancestor separators. Private D3 costs
// arrive from exact CPU/GPU oracles; feasible upper costs may decrease in place.
#include "gurobi_c++.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#define API extern "C" __declspec(dllexport)
namespace {
thread_local std::string error;
struct Master {
    int M, F, K, A, P, R;
    GRBEnv env;
    GRBModel model;
    std::vector<GRBConstr> norm, sep;
    std::vector<GRBVar> vars;
    std::vector<GRBConstr> audit_rows;
    std::vector<GRBVar> audit_vars;
    std::vector<int> separator_ids;
    std::vector<unsigned char> row, active;
    std::vector<int> indices;
    std::string output;
    Master(int m, int f, int k, int method)
        : M(m), F(f), K(k), A(f + k), P(m == 2 ? f + k : f * (f + k) + k), R(m == 2 ? P : 2 * P + A),
          env(true), model(start(env)), sep(R), vars(M * P), row(R, 0), active(M * P, 0) {
        model.set(GRB_IntParam_Threads, 1);
        model.set(GRB_IntParam_Seed, 20260905);
        model.set(GRB_IntParam_Method, method);
        model.set(GRB_IntParam_DualReductions, 0);
        model.set(GRB_DoubleParam_FeasibilityTol, 1e-9);
        model.set(GRB_DoubleParam_OptimalityTol, 1e-9);
        for (int q = 0; q < M; ++q) {
            norm.push_back(model.addConstr(GRBLinExpr() == 1.));
            audit_rows.push_back(norm.back());
        }
    }
    static GRBEnv &start(GRBEnv &e) {
        e.set(GRB_IntParam_OutputFlag, 0);
        e.start();
        return e;
    }
    int root(int s) const { return s < F * A ? s / A : F + s - F * A; }
    int degree(int q) const { return M == 2 || q == 0 || q == 3 ? 1 : 2; }
    int edge(int q, int s, int slot) const {
        if (M == 2 || q == 0)
            return s;
        if (q == 1)
            return slot == 0 ? s : P + root(s);
        if (q == 2)
            return slot == 0 ? P + root(s) : P + A + s;
        return P + A + s;
    }
    double sign(int q, int slot) const {
        if (M == 2)
            return q == 0 ? 1. : -1.;
        return q == 0 ? 1. : (q == 3 ? -1. : (slot == 0 ? -1. : 1.));
    }
    void update(int count, const int *ids, const double *costs) {
        for (int j = 0; j < count; ++j) {
            int id = ids[j];
            if (id < 0 || id >= M * P || !std::isfinite(costs[j]) || costs[j] < -1e-9)
                throw std::runtime_error("Invalid native column");
            int q = id / P, s = id % P;
            for (int slot = 0; slot < degree(q); ++slot) {
                int e = edge(q, s, slot);
                if (!row[e]) {
                    sep[e] = model.addConstr(GRBLinExpr() == 0.);
                    row[e] = 1;
                    audit_rows.push_back(sep[e]);
                    separator_ids.push_back(e);
                }
            }
        }
        model.update();
        for (int j = 0; j < count; ++j) {
            int id = ids[j], q = id / P, s = id % P;
            if (active[id])
                vars[id].set(GRB_DoubleAttr_Obj, costs[j]);
            else {
                GRBColumn col;
                col.addTerm(1., norm[q]);
                for (int slot = 0; slot < degree(q); ++slot)
                    col.addTerm(sign(q, slot), sep[edge(q, s, slot)]);
                vars[id] = model.addVar(0., GRB_INFINITY, costs[j], GRB_CONTINUOUS, col);
                audit_vars.push_back(vars[id]);
                active[id] = 1;
                indices.push_back(id);
            }
        }
        model.update();
    }
    int solve_arrays(double seconds, double *alpha, double *pi, int *support_ids, double *support_values,
                     double *info) {
        const auto start = std::chrono::steady_clock::now();
        model.set(GRB_DoubleParam_TimeLimit, std::max(1e-6, seconds));
        model.optimize();
        const auto optimized = std::chrono::steady_clock::now();
        const int code = model.get(GRB_IntAttr_Status);
        std::fill(info, info + 8, 0.);
        info[1] = double(indices.size());
        info[2] = model.get(GRB_IntAttr_NumConstrs);
        info[6] = std::chrono::duration<double>(optimized - start).count();
        if (code != GRB_OPTIMAL)
            return code;
        std::unique_ptr<double[]> prices(
            model.get(GRB_DoubleAttr_Pi, audit_rows.data(), int(audit_rows.size())));
        std::unique_ptr<double[]> slacks(
            model.get(GRB_DoubleAttr_Slack, audit_rows.data(), int(audit_rows.size())));
        std::unique_ptr<double[]> values(
            model.get(GRB_DoubleAttr_X, audit_vars.data(), int(audit_vars.size())));
        std::unique_ptr<double[]> reduced(
            model.get(GRB_DoubleAttr_RC, audit_vars.data(), int(audit_vars.size())));
        info[0] = model.get(GRB_DoubleAttr_ObjVal);
        info[4] = 1e100;
        std::copy(prices.get(), prices.get() + M, alpha);
        std::fill(pi, pi + R, 0.);
        for (size_t j = 0; j < separator_ids.size(); ++j)
            pi[separator_ids[j]] = prices[M + j];
        for (size_t j = 0; j < audit_rows.size(); ++j)
            info[3] = std::max(info[3], std::abs(slacks[j]));
        int count = 0;
        for (size_t j = 0; j < indices.size(); ++j) {
            info[4] = std::min(info[4], reduced[j]);
            if (values[j] > 1e-9) {
                support_ids[count] = indices[j];
                support_values[count] = values[j];
                ++count;
            }
        }
        info[5] = count;
        if (info[3] > 1e-7 || info[4] < -1e-7)
            throw std::runtime_error("Native RMP numerical audit failed");
        info[7] = std::chrono::duration<double>(std::chrono::steady_clock::now() - optimized).count();
        return code;
    }
    const char *solve(double seconds) {
        const auto start = std::chrono::steady_clock::now();
        model.set(GRB_DoubleParam_TimeLimit, std::max(1e-6, seconds));
        model.optimize();
        const auto optimized = std::chrono::steady_clock::now();
        std::ostringstream os;
        os << std::setprecision(17);
        int code = model.get(GRB_IntAttr_Status);
        os << "{\"status\":" << code << ",\"columns\":" << indices.size()
           << ",\"rows\":" << model.get(GRB_IntAttr_NumConstrs);
        if (code == GRB_OPTIMAL) {
            // Bulk attribute reads preserve the model, basis, dual solution and
            // numerical audit while avoiding per-column/per-row API calls.
            std::unique_ptr<double[]> prices(
                model.get(GRB_DoubleAttr_Pi, audit_rows.data(), int(audit_rows.size())));
            std::unique_ptr<double[]> slacks(
                model.get(GRB_DoubleAttr_Slack, audit_rows.data(), int(audit_rows.size())));
            std::unique_ptr<double[]> values(
                model.get(GRB_DoubleAttr_X, audit_vars.data(), int(audit_vars.size())));
            std::unique_ptr<double[]> reduced(
                model.get(GRB_DoubleAttr_RC, audit_vars.data(), int(audit_vars.size())));
            double residual = 0, minrc = 1e100;
            for (size_t j = 0; j < audit_rows.size(); ++j)
                residual = std::max(residual, std::abs(slacks[j]));
            os << ",\"objective\":" << model.get(GRB_DoubleAttr_ObjVal) << ",\"alpha\":[";
            for (int q = 0; q < M; ++q) {
                if (q)
                    os << ",";
                os << prices[q];
            }
            os << "],\"pi\":[";
            bool comma = false;
            // Keep the previous separator-id order in the public result.
            std::vector<double> separator_prices(R, 0.);
            for (size_t j = 0; j < separator_ids.size(); ++j)
                separator_prices[separator_ids[j]] = prices[M + j];
            for (int e = 0; e < R; ++e)
                if (row[e]) {
                    double value = separator_prices[e];
                    if (value == 0.)
                        continue;
                    if (comma)
                        os << ",";
                    comma = true;
                    os << "[" << e << "," << value << "]";
                }
            os << "],\"support\":[";
            comma = false;
            for (size_t j = 0; j < indices.size(); ++j) {
                int id = indices[j];
                minrc = std::min(minrc, reduced[j]);
                double x = values[j];
                if (x <= 1e-9)
                    continue;
                if (comma)
                    os << ",";
                comma = true;
                os << "[" << id << "," << x << "]";
            }
            os << "],\"max_equality_residual\":" << residual << ",\"minimum_active_reduced_cost\":" << minrc;
            if (residual > 1e-7 || minrc < -1e-7)
                throw std::runtime_error("Native RMP numerical audit failed");
        }
        const auto extracted = std::chrono::steady_clock::now();
        os << ",\"native_optimize_seconds\":" << std::chrono::duration<double>(optimized - start).count()
           << ",\"native_extract_seconds\":" << std::chrono::duration<double>(extracted - optimized).count();
        os << "}";
        output = os.str();
        return output.c_str();
    }
};
} // namespace
API const char *crmp_error() { return error.c_str(); }
API void *crmp_create(int M, int F, int K, int method) {
    try {
        error.clear();
        if ((M != 2 && M != 4) || F < 1 || K < 1 || 4LL * (1LL * F * (F + 1LL * K) + K) > 2000000000LL)
            throw std::runtime_error("Invalid RMP dimensions");
        return new Master(M, F, K, method);
    } catch (const GRBException &e) {
        error = e.getMessage();
        return nullptr;
    } catch (const std::exception &e) {
        error = e.what();
        return nullptr;
    }
}
API int crmp_update(void *p, int n, const int *ids, const double *costs) {
    try {
        static_cast<Master *>(p)->update(n, ids, costs);
        return 0;
    } catch (const GRBException &e) {
        error = e.getMessage();
        return 1;
    } catch (const std::exception &e) {
        error = e.what();
        return 1;
    }
}
API const char *crmp_solve(void *p, double seconds) {
    try {
        return static_cast<Master *>(p)->solve(seconds);
    } catch (const GRBException &e) {
        error = e.getMessage();
        return nullptr;
    } catch (const std::exception &e) {
        error = e.what();
        return nullptr;
    }
}
API int crmp_solve_arrays(void *p, double seconds, double *alpha, double *pi, int *ids, double *values,
                          double *info) {
    try {
        return static_cast<Master *>(p)->solve_arrays(seconds, alpha, pi, ids, values, info);
    } catch (const GRBException &e) {
        error = e.getMessage();
        return -1;
    } catch (const std::exception &e) {
        error = e.what();
        return -1;
    }
}
API void crmp_destroy(void *p) { delete static_cast<Master *>(p); }
