// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, the ibUMAP authors.
//
// The kernels in this file are C++ ports of kernels in kernels/cpu/ibfft.py and
// optimizers/ibumap_optimizer.py, which are adapted from t-FDP
// (https://github.com/Ideas-Laboratory/t-fdp) with the permission of its
// author, from FIt-SNE's nbodyfft (MIT), and from umap-learn (BSD-3-Clause,
// Copyright (c) 2017, Leland McInnes). See THIRD_PARTY_NOTICES.md.
//
// Optional oneTBB kernels for the CPU ibUMAP p=1 layout.
//
// Each kernel reproduces a Numba kernel statement for statement, so a layout
// that uses them is bitwise identical to the Numba layout when the module is
// compiled without floating-point contraction (-ffp-contract=off):
//
//   attraction    optimizers/ibumap_optimizer.py  UMAP_AttrForce_sampling[_counted]
//   bounds        kernels/cpu/ibfft.py            _bounds_finite_partials
//   box           kernels/cpu/ibfft.py            Box_idx
//   fused_update  kernels/cpu/ibfft.py            NegF_p1_fused_update
//
// The kernels run in persistent task arenas whose concurrency equals the
// caller's Numba mask. Numba's TBB layer builds and destroys an arena for every
// parallel region; keeping the arena avoids that cost on small graphs. The
// module must use the libtbb that Numba loaded; kernels/cpu/native_layout.py
// checks this.
//
// With oneTBB headers that provide the parallel-phase preview (2023.1 or
// newer), the module can also hold a global_control that makes worker threads
// leave idle arenas at once instead of spinning. Numba creates its arenas per
// call, and oneTBB reads the policy when an arena is initialized, so the
// control applies to every Numba parallel region started while it is held.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#ifndef TBB_PREVIEW_PARALLEL_PHASE
#define TBB_PREVIEW_PARALLEL_PHASE 1
#endif
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_reduce.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/version.h>

#if defined(TBB_HAS_PARALLEL_PHASE)
#define IBUMAP_TBB_LEAVE_POLICY 1
#else
#define IBUMAP_TBB_LEAVE_POLICY 0
#endif

namespace {

namespace tbb = oneapi::tbb;
using RowRange = tbb::blocked_range<std::int64_t>;

// ---------------------------------------------------------------------------
// Runtime capabilities, arenas and the leave-policy control
// ---------------------------------------------------------------------------

bool fast_leave_supported()
{
#if IBUMAP_TBB_LEAVE_POLICY
    // An older runtime of the same ABI may not know the preview parameter.
    return TBB_runtime_interface_version() >= TBB_INTERFACE_VERSION;
#else
    return false;
#endif
}

std::mutex arena_mutex;
// Arenas are intentionally never destroyed: destroying them during interpreter
// shutdown could race with oneTBB's own finalization.
std::map<std::pair<int, bool>, tbb::task_arena*> arenas;

tbb::task_arena& layout_arena(int threads, bool fast)
{
    std::lock_guard<std::mutex> lock(arena_mutex);
    const auto key = std::make_pair(threads, fast);
    const auto found = arenas.find(key);
    if (found != arenas.end()) {
        return *found->second;
    }
    tbb::task_arena* arena = nullptr;
#if IBUMAP_TBB_LEAVE_POLICY
    if (fast) {
        arena = new tbb::task_arena(
            threads, 1, tbb::task_arena::priority::normal,
            tbb::task_arena::leave_policy::fast);
    }
#endif
    if (arena == nullptr) {
        arena = new tbb::task_arena(threads);
    }
    arenas.emplace(key, arena);
    return *arena;
}

std::mutex leave_mutex;
int leave_references = 0;
#if IBUMAP_TBB_LEAVE_POLICY
tbb::global_control* leave_control = nullptr;
#endif

// ---------------------------------------------------------------------------
// Buffer helpers
// ---------------------------------------------------------------------------

enum class Kind { f32, f64, i32, i64, other };

Kind kind_of(const Py_buffer& view)
{
    const char* format = view.format != nullptr ? view.format : "B";
    while (*format == '@' || *format == '=' || *format == '<') {
        ++format;
    }
    if (format[0] == '\0' || format[1] != '\0') {
        return Kind::other;
    }
    const char code = format[0];
    if (code == 'f' && view.itemsize == 4) return Kind::f32;
    if (code == 'd' && view.itemsize == 8) return Kind::f64;
    if ((code == 'i' || code == 'l') && view.itemsize == 4) return Kind::i32;
    if ((code == 'l' || code == 'q') && view.itemsize == 8) return Kind::i64;
    return Kind::other;
}

class View {
public:
    View() = default;
    View(const View&) = delete;
    View& operator=(const View&) = delete;
    ~View()
    {
        if (held_) {
            PyBuffer_Release(&view_);
        }
    }

    bool acquire(PyObject* object, bool writable, const char* name)
    {
        int flags = PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
        if (writable) {
            flags |= PyBUF_WRITABLE;
        }
        if (PyObject_GetBuffer(object, &view_, flags) < 0) {
            PyErr_Format(PyExc_ValueError,
                         "%s must be a C-contiguous%s array", name,
                         writable ? " writable" : "");
            return false;
        }
        held_ = true;
        return true;
    }

    Kind kind() const { return kind_of(view_); }
    int ndim() const { return view_.ndim; }
    Py_ssize_t shape(int axis) const { return view_.shape[axis]; }
    Py_ssize_t size() const { return view_.itemsize == 0 ? 0 : view_.len / view_.itemsize; }
    template <class T> T* data() const { return static_cast<T*>(view_.buf); }

private:
    Py_buffer view_{};
    bool held_ = false;
};

bool fail(const char* message)
{
    PyErr_SetString(PyExc_ValueError, message);
    return false;
}

// A (rows, 2) array of the given kind with at least `rows` rows.
bool is_pairs(const View& view, Kind kind, std::int64_t rows)
{
    return view.kind() == kind && view.ndim() == 2 && view.shape(1) == 2
           && view.shape(0) >= rows;
}

bool is_vector(const View& view, Kind kind, std::int64_t length)
{
    return view.kind() == kind && view.ndim() == 1 && view.shape(0) >= length;
}

bool valid_threads(int threads)
{
    if (threads < 1) {
        return fail("threads must be positive");
    }
    return true;
}

bool valid_leave(int fast)
{
    if (fast && !fast_leave_supported()) {
        PyErr_SetString(PyExc_RuntimeError,
                        "this oneTBB runtime does not support the fast leave policy");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

inline double clip4(double value)
{
    // umap.layouts.clip
    if (value > 4.0) return 4.0;
    if (value < -4.0) return -4.0;
    return value;
}

template <class Index>
std::int64_t attraction_kernel(
    tbb::task_arena& arena, const float* embedding, float* force,
    const Index* offsets, const Index* targets, const double* intervals,
    double* next_sample, std::int64_t rows, double a, double b, double alpha,
    std::int64_t epoch, std::int32_t* counts, float* weights, double unit)
{
    const double now = static_cast<double>(epoch);
    // One row: the edge order, float32 differences and distance, and float64
    // powers and accumulation follow UMAP_AttrForce_sampling.
    auto row_force = [=](std::int64_t row) -> std::int32_t {
        const float x = embedding[2 * row];
        const float y = embedding[2 * row + 1];
        double fx = 0.0;
        double fy = 0.0;
        std::int32_t active = 0;
        const std::int64_t end = static_cast<std::int64_t>(offsets[row + 1]);
        for (std::int64_t edge = static_cast<std::int64_t>(offsets[row]); edge < end; ++edge) {
            if (next_sample[edge] <= now) {
                next_sample[edge] += intervals[edge];
                ++active;
                const std::int64_t target = static_cast<std::int64_t>(targets[edge]);
                const float dx = x - embedding[2 * target];
                const float dy = y - embedding[2 * target + 1];
                const float distance = dx * dx + dy * dy;
                double gradient = 0.0;
                if (distance > 0.0f) {
                    const double power = std::pow(static_cast<double>(distance), b);
                    gradient = -2.0 * a * b * (power / distance);
                    gradient /= a * power + 1.0;
                }
                fx += alpha * clip4(gradient * dx);
                fy += alpha * clip4(gradient * dy);
            }
        }
        force[2 * row] = static_cast<float>(fx);
        force[2 * row + 1] = static_cast<float>(fy);
        return active;
    };

    if (counts == nullptr) {
        arena.execute([&] {
            tbb::parallel_for(RowRange(0, rows, 128), [&](const RowRange& range) {
                for (auto row = range.begin(); row != range.end(); ++row) {
                    row_force(row);
                }
            });
        });
        return 0;
    }
    return arena.execute([&] {
        return tbb::parallel_reduce(
            RowRange(0, rows, 128), std::int64_t{0},
            [&](const RowRange& range, std::int64_t total) {
                for (auto row = range.begin(); row != range.end(); ++row) {
                    const std::int32_t active = row_force(row);
                    counts[row] = active;
                    if (weights != nullptr) {
                        // active * unit in float64, rounded once to float32.
                        weights[row] = static_cast<float>(static_cast<double>(active) * unit);
                    }
                    total += active;
                }
                return total;
            },
            [](std::int64_t left, std::int64_t right) { return left + right; });
    });
}

void bounds_kernel(tbb::task_arena& arena, const float* values, std::int64_t size,
                   std::int64_t chunk_size, std::int64_t chunks, float* minimum,
                   float* maximum, std::int64_t* nonfinite)
{
    arena.execute([&] {
        tbb::parallel_for(RowRange(0, chunks, 1), [&](const RowRange& range) {
            for (auto chunk = range.begin(); chunk != range.end(); ++chunk) {
                const std::int64_t start = chunk * chunk_size;
                const std::int64_t stop = start + chunk_size < size ? start + chunk_size : size;
                float low = INFINITY;
                float high = -INFINITY;
                std::int64_t bad = 0;
                for (std::int64_t index = start; index < stop; ++index) {
                    const float value = values[index];
                    if (std::isfinite(value)) {
                        if (value < low) low = value;
                        if (value > high) high = value;
                    } else {
                        ++bad;
                    }
                }
                minimum[chunk] = low;
                maximum[chunk] = high;
                nonfinite[chunk] = bad;
            }
        });
    });
}

void box_kernel(tbb::task_arena& arena, std::int32_t* index, const float* points,
                std::int64_t rows, float width, float minimum, int boxes)
{
    const float last = static_cast<float>(boxes - 1);
    arena.execute([&] {
        tbb::parallel_for(RowRange(0, 2 * rows, 512), [&](const RowRange& range) {
            for (auto k = range.begin(); k != range.end(); ++k) {
                // Box_idx: truncate toward zero, then clamp to [0, boxes - 1].
                const float bin = (points[k] - minimum) / width;
                std::int32_t cell = 0;
                if (bin >= last) {
                    cell = boxes - 1;
                } else if (bin > 0.0f) {
                    cell = static_cast<std::int32_t>(bin);
                }
                index[k] = cell;
            }
        });
    });
}

void fused_update_kernel(tbb::task_arena& arena, float* embedding, const float* attraction,
                         const std::int32_t* index, const float* mesh,
                         const float* neg_effects, std::int64_t rows, int boxes,
                         double alpha, bool clip_enabled, double clip_norm)
{
    const std::int64_t side = 2LL * boxes;
    const std::int64_t plane = side * side;
    arena.execute([&] {
        tbb::parallel_for(RowRange(0, rows, 256), [&](const RowRange& range) {
            for (auto row = range.begin(); row != range.end(); ++row) {
                const std::int64_t cell =
                    (static_cast<std::int64_t>(index[2 * row]) + boxes) * side
                    + static_cast<std::int64_t>(index[2 * row + 1]) + boxes;
                const float common = mesh[2 * plane + cell];
                const float raw_x = common * embedding[2 * row] - mesh[cell];
                const float raw_y = common * embedding[2 * row + 1] - mesh[plane + cell];
                // _apply_fused_m2p_update: raw * alpha, then the degree
                // effect, then norm clipping, then attr + repl.
                double force_x = raw_x * alpha;
                double force_y = raw_y * alpha;
                force_x *= neg_effects[row];
                force_y *= neg_effects[row];
                if (clip_enabled) {
                    const double norm = std::sqrt(force_x * force_x + force_y * force_y);
                    double scale = clip_norm / (norm + 1e-12);
                    if (!(scale < 1.0)) scale = 1.0;
                    force_x *= scale;
                    force_y *= scale;
                }
                embedding[2 * row] = static_cast<float>(
                    embedding[2 * row] + (attraction[2 * row] + force_x));
                embedding[2 * row + 1] = static_cast<float>(
                    embedding[2 * row + 1] + (attraction[2 * row + 1] + force_y));
            }
        });
    });
}

// ---------------------------------------------------------------------------
// Python entry points
// ---------------------------------------------------------------------------

template <class Body>
bool run_without_gil(Body body)
{
    std::string error;
    Py_BEGIN_ALLOW_THREADS
    try {
        body();
    } catch (const std::exception& exception) {
        error = exception.what();
        if (error.empty()) error = "C++ exception";
    } catch (...) {
        error = "unknown C++ exception";
    }
    Py_END_ALLOW_THREADS
    if (!error.empty()) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return false;
    }
    return true;
}

PyObject* attraction(PyObject*, PyObject* args)
{
    PyObject *force_object, *embedding_object, *offsets_object, *targets_object;
    PyObject *intervals_object, *next_object, *counts_object, *weights_object;
    double a, b, alpha, unit;
    long long epoch;
    int threads, fast;
    if (!PyArg_ParseTuple(args, "OOOOOOdddLiiOOd", &force_object, &embedding_object,
                          &offsets_object, &targets_object, &intervals_object,
                          &next_object, &a, &b, &alpha, &epoch, &threads, &fast,
                          &counts_object, &weights_object, &unit)) {
        return nullptr;
    }
    if (!valid_threads(threads) || !valid_leave(fast)) return nullptr;
    View force, embedding, offsets, targets, intervals, next_sample, counts, weights;
    if (!force.acquire(force_object, true, "attr_force")
        || !embedding.acquire(embedding_object, false, "embedding")
        || !offsets.acquire(offsets_object, false, "edgesrc")
        || !targets.acquire(targets_object, false, "edgetgt")
        || !intervals.acquire(intervals_object, false, "epochs_per_sample")
        || !next_sample.acquire(next_object, true, "epoch_of_next_sample")) {
        return nullptr;
    }
    const bool counted = counts_object != Py_None;
    if (counted && !counts.acquire(counts_object, true, "counts")) return nullptr;
    const bool weighted = weights_object != Py_None;
    if (weighted && !counted) {
        fail("weights require counts");
        return nullptr;
    }
    if (weighted && !weights.acquire(weights_object, true, "weights")) return nullptr;

    if (embedding.kind() != Kind::f32 || embedding.ndim() != 2 || embedding.shape(1) != 2) {
        fail("embedding must be a (n, 2) float32 array");
        return nullptr;
    }
    const std::int64_t rows = embedding.shape(0);
    const std::int64_t edges = targets.size();
    const Kind index_kind = offsets.kind();
    if (!is_pairs(force, Kind::f32, rows)
        || (index_kind != Kind::i32 && index_kind != Kind::i64)
        || !is_vector(offsets, index_kind, rows + 1)
        || targets.kind() != index_kind || targets.ndim() != 1
        || !is_vector(intervals, Kind::f64, edges)
        || !is_vector(next_sample, Kind::f64, edges)
        || (counted && !is_vector(counts, Kind::i32, rows))
        || (weighted && !is_vector(weights, Kind::f32, rows))) {
        fail("invalid attraction array shapes or dtypes");
        return nullptr;
    }
    // Cheap CSR sanity check; per-edge targets are trusted like in Numba.
    const std::int64_t first = index_kind == Kind::i32
        ? offsets.data<std::int32_t>()[0] : offsets.data<std::int64_t>()[0];
    const std::int64_t last = index_kind == Kind::i32
        ? offsets.data<std::int32_t>()[rows] : offsets.data<std::int64_t>()[rows];
    if (first < 0 || last > edges || first > last) {
        fail("edgesrc does not index edgetgt");
        return nullptr;
    }

    tbb::task_arena& arena = layout_arena(threads, fast != 0);
    std::int64_t total = 0;
    const bool ok = run_without_gil([&] {
        std::int32_t* count_data = counted ? counts.data<std::int32_t>() : nullptr;
        float* weight_data = weighted ? weights.data<float>() : nullptr;
        if (index_kind == Kind::i32) {
            total = attraction_kernel(
                arena, embedding.data<float>(), force.data<float>(),
                offsets.data<std::int32_t>(), targets.data<std::int32_t>(),
                intervals.data<double>(), next_sample.data<double>(), rows, a, b, alpha,
                static_cast<std::int64_t>(epoch), count_data, weight_data, unit);
        } else {
            total = attraction_kernel(
                arena, embedding.data<float>(), force.data<float>(),
                offsets.data<std::int64_t>(), targets.data<std::int64_t>(),
                intervals.data<double>(), next_sample.data<double>(), rows, a, b, alpha,
                static_cast<std::int64_t>(epoch), count_data, weight_data, unit);
        }
    });
    if (!ok) return nullptr;
    return PyLong_FromLongLong(static_cast<long long>(total));
}

PyObject* bounds(PyObject*, PyObject* args)
{
    PyObject *values_object, *minimum_object, *maximum_object, *bad_object;
    long long chunk_size;
    int threads, fast;
    if (!PyArg_ParseTuple(args, "OLOOOii", &values_object, &chunk_size, &minimum_object,
                          &maximum_object, &bad_object, &threads, &fast)) {
        return nullptr;
    }
    if (!valid_threads(threads) || !valid_leave(fast)) return nullptr;
    if (chunk_size < 1) {
        fail("chunk_size must be positive");
        return nullptr;
    }
    View values, minimum, maximum, bad;
    if (!values.acquire(values_object, false, "values")
        || !minimum.acquire(minimum_object, true, "partial_min")
        || !maximum.acquire(maximum_object, true, "partial_max")
        || !bad.acquire(bad_object, true, "partial_bad")) {
        return nullptr;
    }
    const std::int64_t size = values.size();
    const std::int64_t chunks = (size + chunk_size - 1) / chunk_size;
    if (values.kind() != Kind::f32 || !is_vector(minimum, Kind::f32, chunks)
        || !is_vector(maximum, Kind::f32, chunks) || !is_vector(bad, Kind::i64, chunks)
        || minimum.shape(0) != chunks) {
        fail("invalid bounds array shapes or dtypes");
        return nullptr;
    }
    tbb::task_arena& arena = layout_arena(threads, fast != 0);
    if (!run_without_gil([&] {
            bounds_kernel(arena, values.data<float>(), size, chunk_size, chunks,
                          minimum.data<float>(), maximum.data<float>(),
                          bad.data<std::int64_t>());
        })) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* box(PyObject*, PyObject* args)
{
    PyObject *index_object, *points_object;
    long long rows;
    double width, minimum;
    int boxes, threads, fast;
    if (!PyArg_ParseTuple(args, "OOLddiii", &index_object, &points_object, &rows, &width,
                          &minimum, &boxes, &threads, &fast)) {
        return nullptr;
    }
    if (!valid_threads(threads) || !valid_leave(fast)) return nullptr;
    if (rows < 0 || boxes < 1) {
        fail("rows must be non-negative and boxes positive");
        return nullptr;
    }
    View index, points;
    if (!index.acquire(index_object, true, "box_idx")
        || !points.acquire(points_object, false, "Y")) {
        return nullptr;
    }
    if (!is_pairs(index, Kind::i32, rows) || !is_pairs(points, Kind::f32, rows)) {
        fail("invalid box_idx or Y shapes or dtypes");
        return nullptr;
    }
    tbb::task_arena& arena = layout_arena(threads, fast != 0);
    if (!run_without_gil([&] {
            box_kernel(arena, index.data<std::int32_t>(), points.data<float>(), rows,
                       static_cast<float>(width), static_cast<float>(minimum), boxes);
        })) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* fused_update(PyObject*, PyObject* args)
{
    PyObject *embedding_object, *attraction_object, *index_object, *mesh_object;
    PyObject *neg_object;
    long long rows;
    int boxes, clip_enabled, threads, fast;
    double alpha, clip_norm;
    if (!PyArg_ParseTuple(args, "OOOOLidOpdii", &embedding_object, &attraction_object,
                          &index_object, &mesh_object, &rows, &boxes, &alpha,
                          &neg_object, &clip_enabled, &clip_norm, &threads, &fast)) {
        return nullptr;
    }
    if (!valid_threads(threads) || !valid_leave(fast)) return nullptr;
    if (rows < 0 || boxes < 1) {
        fail("rows must be non-negative and boxes positive");
        return nullptr;
    }
    View embedding, attraction_force, index, mesh, neg_effects;
    if (!embedding.acquire(embedding_object, true, "embedding")
        || !attraction_force.acquire(attraction_object, false, "attr_force")
        || !index.acquire(index_object, false, "box_idx")
        || !mesh.acquire(mesh_object, false, "y_tilde_values")
        || !neg_effects.acquire(neg_object, false, "neg_effects")) {
        return nullptr;
    }
    const Py_ssize_t side = 2 * static_cast<Py_ssize_t>(boxes);
    if (!is_pairs(embedding, Kind::f32, rows) || !is_pairs(attraction_force, Kind::f32, rows)
        || !is_pairs(index, Kind::i32, rows) || !is_vector(neg_effects, Kind::f32, rows)
        || mesh.kind() != Kind::f32 || mesh.ndim() != 3 || mesh.shape(0) != 3
        || mesh.shape(1) != side || mesh.shape(2) != side) {
        fail("invalid fused update array shapes or dtypes");
        return nullptr;
    }
    tbb::task_arena& arena = layout_arena(threads, fast != 0);
    if (!run_without_gil([&] {
            fused_update_kernel(arena, embedding.data<float>(), attraction_force.data<float>(),
                                index.data<std::int32_t>(), mesh.data<float>(),
                                neg_effects.data<float>(), rows, boxes, alpha,
                                clip_enabled != 0, clip_norm);
        })) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* acquire_fast_leave(PyObject*, PyObject*)
{
    if (!valid_leave(1)) return nullptr;
#if IBUMAP_TBB_LEAVE_POLICY
    try {
        std::lock_guard<std::mutex> lock(leave_mutex);
        if (leave_references == 0) {
            leave_control = new tbb::global_control(
                tbb::global_control::leave_policy,
                static_cast<std::size_t>(tbb::task_arena::leave_policy::fast));
        }
        ++leave_references;
    } catch (const std::exception& exception) {
        PyErr_SetString(PyExc_RuntimeError, exception.what());
        return nullptr;
    }
#endif
    Py_RETURN_NONE;
}

PyObject* release_fast_leave(PyObject*, PyObject*)
{
    std::lock_guard<std::mutex> lock(leave_mutex);
    if (leave_references == 0) {
        PyErr_SetString(PyExc_RuntimeError, "the fast leave policy is not held");
        return nullptr;
    }
    --leave_references;
#if IBUMAP_TBB_LEAVE_POLICY
    if (leave_references == 0) {
        delete leave_control;
        leave_control = nullptr;
    }
#endif
    Py_RETURN_NONE;
}

PyObject* fast_leave_active(PyObject*, PyObject*)
{
#if IBUMAP_TBB_LEAVE_POLICY
    if (fast_leave_supported()) {
        const bool active = tbb::global_control::active_value(tbb::global_control::leave_policy)
            == static_cast<std::size_t>(tbb::task_arena::leave_policy::fast);
        return PyBool_FromLong(active);
    }
#endif
    Py_RETURN_FALSE;
}

PyObject* runtime_info(PyObject*, PyObject*)
{
    const char* library = "";
#if !defined(_WIN32)
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&TBB_runtime_version), &info) != 0
        && info.dli_fname != nullptr) {
        library = info.dli_fname;
    }
#endif
    return Py_BuildValue(
        "{s:s,s:i,s:i,s:O,s:s}",
        "tbb_runtime_version", TBB_runtime_version(),
        "runtime_interface_version", TBB_runtime_interface_version(),
        "compiled_interface_version", TBB_INTERFACE_VERSION,
        "fast_leave_supported", fast_leave_supported() ? Py_True : Py_False,
        "tbb_library", library);
}

PyMethodDef methods[] = {
    {"attraction", attraction, METH_VARARGS,
     "Sampled attraction (optionally counted) in a persistent task arena."},
    {"bounds", bounds, METH_VARARGS, "Per-chunk finite minimum, maximum and count."},
    {"box", box, METH_VARARGS, "Assign p=1 grid boxes."},
    {"fused_update", fused_update, METH_VARARGS, "Fused p=1 M2P and embedding update."},
    {"acquire_fast_leave", acquire_fast_leave, METH_NOARGS,
     "Hold a global oneTBB fast leave policy (reference counted)."},
    {"release_fast_leave", release_fast_leave, METH_NOARGS,
     "Release one hold of the fast leave policy."},
    {"fast_leave_active", fast_leave_active, METH_NOARGS,
     "Whether the active oneTBB leave policy is fast."},
    {"runtime_info", runtime_info, METH_NOARGS, "oneTBB runtime and build information."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_tbb_layout",
    "Optional oneTBB kernels for the CPU ibUMAP layout.",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__tbb_layout() { return PyModule_Create(&module); }
