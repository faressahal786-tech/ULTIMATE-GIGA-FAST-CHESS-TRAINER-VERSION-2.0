// Tensor primitives: construction, element access and the float kernels
// shared by the whole trainer (matmul, dot, axpy, row softmax).
//
// Storage is row-major: element (r, c) of a 2-D tensor is data[r * cols + c],
// so a row of a matrix is contiguous - the matmul loop order below (i-k-j)
// streams whole rows of both b and out and auto-vectorizes.
//
// Performance notes:
//   * The i-k-j loop is kept (per output element k accumulates in increasing
//     order, so results match the naive reference to the last ulp), but the row
//     pointers are marked __restrict: out never aliases a or b here (aliased
//     operands are copied above), and without that promise GCC refuses to
//     vectorize `c += a * b` because it cannot prove the stores to c do not
//     clobber b.
//   * Columns are processed in tiles so the active slice of b stays cache
//     resident across the whole k loop.
//   * Large products are split into row blocks across a persistent worker
//     pool (see ThreadPool below); small ones stay on the calling thread.

#include "ps/tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace ps {

Tensor::Tensor(std::vector<int> shape, float fill)
    : shape(std::move(shape))
{
    long long count = 1;
    for (const int dim : this->shape) {
        if (dim < 0) {
            throw std::invalid_argument("Tensor: negative dimension in shape");
        }
        count *= dim;
    }
    if (this->shape.empty()) {
        count = 0;  // documented: an empty shape has size 0
    }
    data.assign(static_cast<std::size_t>(count), fill);
}

int Tensor::size() const
{
    if (shape.empty()) {
        return 0;
    }
    long long count = 1;
    for (const int dim : shape) {
        count *= dim;
    }
    return static_cast<int>(count);
}

int Tensor::rows() const
{
    return shape.empty() ? 0 : shape[0];
}

int Tensor::cols() const
{
    return shape.size() >= 2 ? shape[1] : 1;
}

float* Tensor::ptr()
{
    return data.data();
}

const float* Tensor::ptr() const
{
    return data.data();
}

float& Tensor::operator()(int r, int c)
{
    assert(r >= 0 && c >= 0 && r < rows() && c < cols());
    return data[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols()) +
                static_cast<std::size_t>(c)];
}

float Tensor::operator()(int r, int c) const
{
    assert(r >= 0 && c >= 0 && r < rows() && c < cols());
    return data[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols()) +
                static_cast<std::size_t>(c)];
}

void Tensor::zero()
{
    std::fill(data.begin(), data.end(), 0.f);
}

void Tensor::fill(float v)
{
    std::fill(data.begin(), data.end(), v);
}

namespace {

// True when rows()/cols() describe the whole tensor: 2-D, or 1-D (a single
// row / column), or empty. Rejects e.g. a 3-D tensor.
bool is_matrix(const Tensor& t)
{
    return static_cast<long long>(t.rows()) * t.cols() == t.size();
}

void check_operand(const Tensor& t, const char* op, const char* name)
{
    if (!is_matrix(t)) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be a 2-D tensor");
    }
}

// ---------------------------------------------------------------------------
// Persistent worker pool
// ---------------------------------------------------------------------------
//
// One pool per process, created on first use and kept for the whole run (the
// trainer calls into the kernels millions of times; spawning threads per call
// would cost more than the work). Tasks are handed out through an atomic
// counter, so a big matmul split into row blocks load-balances itself, and the
// calling thread participates instead of idling.
//
// Workers spin briefly before blocking: a training step issues many parallel
// kernels back to back, so most of the time the next batch is already there
// and a Windows condition-variable wake (several microseconds per thread)
// would dwarf the work.
//
// Thread count: std::thread::hardware_concurrency(), capped at 16, including
// the caller. PS_THREADS overrides it (handy for scaling measurements).

void cpu_relax()
{
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

class ThreadPool {
public:
    static ThreadPool& instance()
    {
        static ThreadPool pool;
        return pool;
    }

    int threads() const { return total_; }

    // Runs fn(0) .. fn(task_count - 1) on the pool and blocks until all are
    // done. fn must be safe to call concurrently on distinct indices.
    void run(int task_count, const std::function<void(int)>& fn)
    {
        if (task_count <= 0) {
            return;
        }
        if (total_ <= 1 || task_count == 1) {
            for (int i = 0; i < task_count; ++i) {
                fn(i);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fn_ = &fn;
            task_count_ = task_count;
            next_.store(0, std::memory_order_relaxed);
            finished_ = 0;
            error_ = nullptr;
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        std::exception_ptr caller_error;
        try {
            for (int i = next_.fetch_add(1, std::memory_order_relaxed); i < task_count;
                 i = next_.fetch_add(1, std::memory_order_relaxed)) {
                fn(i);
            }
        } catch (...) {
            caller_error = std::current_exception();
        }
        std::exception_ptr worker_error;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [this] { return finished_ == workers_; });
            worker_error = error_;
        }
        if (caller_error != nullptr) {
            std::rethrow_exception(caller_error);
        }
        if (worker_error != nullptr) {
            std::rethrow_exception(worker_error);
        }
    }

private:
    ThreadPool()
    {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) {
            hw = 1;
        }
        int total = static_cast<int>(std::min(hw, 16u));
        if (const char* env = std::getenv("PS_THREADS")) {
            const int wanted = std::atoi(env);
            if (wanted > 0) {
                total = std::min(wanted, 64);
            }
        }
        for (int i = 0; i < total - 1; ++i) {
            try {
                worker_threads_.emplace_back([this] { worker_loop(); });
            } catch (...) {
                break;  // keep whatever threads started; the caller helps too
            }
        }
        workers_ = static_cast<int>(worker_threads_.size());
        total_ = workers_ + 1;
    }

    ~ThreadPool()
    {
        stop_.store(true, std::memory_order_relaxed);
        wake_.notify_all();
        for (std::thread& thread : worker_threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    void worker_loop()
    {
        int observed = 0;  // per-worker: the last generation this thread served
        for (;;) {
            // Spin briefly: the next batch usually arrives right away.
            int spins = 0;
            while (generation_.load(std::memory_order_acquire) == observed) {
                if (stop_.load(std::memory_order_relaxed)) {
                    return;
                }
                if (spins++ >= kSpinIterations) {
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait(lock, [this, observed] {
                        return stop_.load(std::memory_order_relaxed) ||
                               generation_.load(std::memory_order_acquire) != observed;
                    });
                    break;
                }
                cpu_relax();
            }
            if (stop_.load(std::memory_order_relaxed)) {
                return;
            }
            const std::function<void(int)>* fn = nullptr;
            int count = 0;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                const int current = generation_.load(std::memory_order_acquire);
                if (current == observed) {
                    continue;  // raced with a sleep decision: wait again
                }
                observed = current;
                fn = fn_;
                count = task_count_;
            }
            try {
                for (int i = next_.fetch_add(1, std::memory_order_relaxed); i < count;
                     i = next_.fetch_add(1, std::memory_order_relaxed)) {
                    (*fn)(i);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_ == nullptr) {
                    error_ = std::current_exception();
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++finished_;
            }
            done_.notify_one();
        }
    }

    // Short spin: shaves the Windows wake latency for back-to-back kernels
    // without burning much CPU when the pool goes idle.
    static constexpr int kSpinIterations = 200;

    std::vector<std::thread> worker_threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(int)>* fn_ = nullptr;
    int task_count_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> generation_{0};
    int finished_ = 0;
    int workers_ = 0;  // spawned workers (not counting the caller)
    int total_ = 1;    // workers + caller
    std::atomic<bool> stop_{false};
    std::exception_ptr error_;
};

}  // namespace

// Internal kernel helpers shared with optim.cpp (both files are always linked
// into the trainer and the test executable).
namespace detail {

int pool_threads()
{
    return ThreadPool::instance().threads();
}

void parallel_for(int task_count, const std::function<void(int)>& fn)
{
    ThreadPool::instance().run(task_count, fn);
}

}  // namespace detail

namespace {

// ---------------------------------------------------------------------------
// GEMM: C[M, N] (+)= A[M, K] * B[K, N]
// ---------------------------------------------------------------------------
//
// Two kernels, same arithmetic contract: every output element accumulates its
// products over k in increasing order (starting from 0, or from the existing C
// value for matmul_accum), so results match the textbook triple loop up to
// FMA-vs-mul+add rounding.
//
//   * AVX2/FMA register kernel (4 rows x 16 columns held in ymm accumulators):
//     C is loaded and stored once per tile instead of once per k, and each
//     loaded slice of B feeds 4 rows. This is the fast path on x86-64.
//   * Portable kernel: one row at a time, i-k-j, with the row pointers marked
//     __restrict so the inner loop vectorizes. Used for leftover rows/columns
//     of the AVX2 path and whenever the compiler has no AVX2/FMA.

constexpr int kBlockCols = 256;  // columns of b kept hot per k sweep
// Below this many multiply-adds threading costs more than it saves.
constexpr long long kParallelThreshold = 1 << 20;

void gemm_rows_generic(const float* __restrict a, const float* __restrict b,
                       float* __restrict c, int row_begin, int row_end, int k, int n,
                       bool accumulate)
{
    for (int i = row_begin; i < row_end; ++i) {
        const float* __restrict arow = a + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
        float* __restrict crow = c + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        if (!accumulate) {
            std::fill(crow, crow + n, 0.f);
        }
        if (k <= 0) {
            continue;
        }
        int j0 = 0;
        for (; j0 + kBlockCols <= n; j0 += kBlockCols) {
            float* __restrict cbase = crow + j0;
            const float* __restrict bbase = b + j0;
            for (int kk = 0; kk < k; ++kk) {
                const float aik = arow[kk];
                const float* __restrict brow =
                    bbase + static_cast<std::size_t>(kk) * static_cast<std::size_t>(n);
                for (int j = 0; j < kBlockCols; ++j) {
                    cbase[j] += aik * brow[j];
                }
            }
        }
        if (j0 < n) {
            const int remaining = n - j0;
            float* __restrict cbase = crow + j0;
            const float* __restrict bbase = b + j0;
            for (int kk = 0; kk < k; ++kk) {
                const float aik = arow[kk];
                const float* __restrict brow =
                    bbase + static_cast<std::size_t>(kk) * static_cast<std::size_t>(n);
                for (int j = 0; j < remaining; ++j) {
                    cbase[j] += aik * brow[j];
                }
            }
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)

// Handles whole 4-row x 16-column tiles with AVX2, then falls back to the
// generic kernel for the remainder.
void gemm_rows_avx2(const float* __restrict a, const float* __restrict b,
                    float* __restrict c, int row_begin, int row_end, int k, int n,
                    bool accumulate)
{
    int i = row_begin;
    for (; i + 4 <= row_end; i += 4) {
        const float* __restrict ar0 = a + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
        const float* __restrict ar1 = ar0 + k;
        const float* __restrict ar2 = ar1 + k;
        const float* __restrict ar3 = ar2 + k;
        float* __restrict cr0 = c + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        float* __restrict cr1 = cr0 + n;
        float* __restrict cr2 = cr1 + n;
        float* __restrict cr3 = cr2 + n;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            __m256 c00, c01, c10, c11, c20, c21, c30, c31;
            if (accumulate) {
                c00 = _mm256_loadu_ps(cr0 + j);
                c01 = _mm256_loadu_ps(cr0 + j + 8);
                c10 = _mm256_loadu_ps(cr1 + j);
                c11 = _mm256_loadu_ps(cr1 + j + 8);
                c20 = _mm256_loadu_ps(cr2 + j);
                c21 = _mm256_loadu_ps(cr2 + j + 8);
                c30 = _mm256_loadu_ps(cr3 + j);
                c31 = _mm256_loadu_ps(cr3 + j + 8);
            } else {
                c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm256_setzero_ps();
            }
            const float* __restrict bbase = b + j;
            for (int kk = 0; kk < k; ++kk) {
                const float* __restrict brow =
                    bbase + static_cast<std::size_t>(kk) * static_cast<std::size_t>(n);
                const __m256 b0 = _mm256_loadu_ps(brow);
                const __m256 b1 = _mm256_loadu_ps(brow + 8);
                const __m256 x0 = _mm256_broadcast_ss(ar0 + kk);
                const __m256 x1 = _mm256_broadcast_ss(ar1 + kk);
                const __m256 x2 = _mm256_broadcast_ss(ar2 + kk);
                const __m256 x3 = _mm256_broadcast_ss(ar3 + kk);
                c00 = _mm256_fmadd_ps(x0, b0, c00);
                c01 = _mm256_fmadd_ps(x0, b1, c01);
                c10 = _mm256_fmadd_ps(x1, b0, c10);
                c11 = _mm256_fmadd_ps(x1, b1, c11);
                c20 = _mm256_fmadd_ps(x2, b0, c20);
                c21 = _mm256_fmadd_ps(x2, b1, c21);
                c30 = _mm256_fmadd_ps(x3, b0, c30);
                c31 = _mm256_fmadd_ps(x3, b1, c31);
            }
            _mm256_storeu_ps(cr0 + j, c00);
            _mm256_storeu_ps(cr0 + j + 8, c01);
            _mm256_storeu_ps(cr1 + j, c10);
            _mm256_storeu_ps(cr1 + j + 8, c11);
            _mm256_storeu_ps(cr2 + j, c20);
            _mm256_storeu_ps(cr2 + j + 8, c21);
            _mm256_storeu_ps(cr3 + j, c30);
            _mm256_storeu_ps(cr3 + j + 8, c31);
        }
        // Tail columns of this 4-row block.
        for (; j < n; ++j) {
            float s0 = accumulate ? cr0[j] : 0.f;
            float s1 = accumulate ? cr1[j] : 0.f;
            float s2 = accumulate ? cr2[j] : 0.f;
            float s3 = accumulate ? cr3[j] : 0.f;
            for (int kk = 0; kk < k; ++kk) {
                const float bv = b[static_cast<std::size_t>(kk) * static_cast<std::size_t>(n) + j];
                s0 += ar0[kk] * bv;
                s1 += ar1[kk] * bv;
                s2 += ar2[kk] * bv;
                s3 += ar3[kk] * bv;
            }
            cr0[j] = s0;
            cr1[j] = s1;
            cr2[j] = s2;
            cr3[j] = s3;
        }
    }
    // Fewer than 4 rows left.
    gemm_rows_generic(a, b, c, i, row_end, k, n, accumulate);
}

#endif  // __AVX2__ && __FMA__

void gemm_rows(const float* __restrict a, const float* __restrict b,
               float* __restrict c, int row_begin, int row_end, int k, int n,
               bool accumulate)
{
#if defined(__AVX2__) && defined(__FMA__)
    gemm_rows_avx2(a, b, c, row_begin, row_end, k, n, accumulate);
#else
    gemm_rows_generic(a, b, c, row_begin, row_end, k, n, accumulate);
#endif
}

void gemm(const float* a, const float* b, float* c, int m, int k, int n,
          bool accumulate)
{
    if (m <= 0 || n <= 0) {
        return;
    }
    const long long ops = static_cast<long long>(m) * k * n;
    int threads = 1;
    if (ops >= kParallelThreshold) {
        threads = detail::pool_threads();
    }
    if (threads <= 1 || m < 2) {
        gemm_rows(a, b, c, 0, m, k, n, accumulate);
        return;
    }
    // The AVX2 kernel works on 4-row blocks, so keep task granularity a
    // multiple of 4; ~4 row blocks per thread give the atomic counter room to
    // balance.
    int rows_per_task = std::max(4, m / (threads * 4));
    rows_per_task = (rows_per_task + 3) & ~3;
    const int tasks = (m + rows_per_task - 1) / rows_per_task;
    detail::parallel_for(tasks, [&](int task) {
        const int begin = task * rows_per_task;
        const int end = std::min(m, begin + rows_per_task);
        gemm_rows(a, b, c, begin, end, k, n, accumulate);
    });
}


}  // namespace

void matmul(const Tensor& a, const Tensor& b, Tensor& out)
{
    check_operand(a, "matmul", "a");
    check_operand(b, "matmul", "b");
    const int M = a.rows();
    const int K = a.cols();
    const int N = b.cols();
    if (b.rows() != K) {
        throw std::invalid_argument(
            "matmul: inner dimensions do not match ([M,K] x [K,N])");
    }

    // out may alias an operand: keep the inputs alive in copies before
    // resizing out.
    Tensor a_copy;
    Tensor b_copy;
    const Tensor* ap = &a;
    const Tensor* bp = &b;
    if (&out == &a) {
        a_copy = a;
        ap = &a_copy;
    }
    if (&out == &b) {
        b_copy = b;
        bp = &b_copy;
    }

    if (out.shape.size() != 2 || out.shape[0] != M || out.shape[1] != N) {
        out.shape = {M, N};
        out.data.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(N));
    }
    gemm(ap->data.data(), bp->data.data(), out.data.data(), M, K, N,
         /*accumulate=*/false);
}

void matmul_accum(const Tensor& a, const Tensor& b, Tensor& out)
{
    check_operand(a, "matmul_accum", "a");
    check_operand(b, "matmul_accum", "b");
    const int M = a.rows();
    const int K = a.cols();
    const int N = b.cols();
    if (b.rows() != K) {
        throw std::invalid_argument(
            "matmul_accum: inner dimensions do not match ([M,K] x [K,N])");
    }
    if (out.rows() != M || out.cols() != N ||
        out.data.size() != static_cast<std::size_t>(M) * static_cast<std::size_t>(N)) {
        throw std::invalid_argument(
            "matmul_accum: out must already have the result shape [M, N]");
    }

    // out may alias an operand: accumulate from copies when it does.
    Tensor a_copy;
    Tensor b_copy;
    const Tensor* ap = &a;
    const Tensor* bp = &b;
    if (&out == &a) {
        a_copy = a;
        ap = &a_copy;
    }
    if (&out == &b) {
        b_copy = b;
        bp = &b_copy;
    }

    gemm(ap->data.data(), bp->data.data(), out.data.data(), M, K, N,
         /*accumulate=*/true);
}

float dot_f32(const float* a, const float* b, int n)
{
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void add_scaled(float* dst, const float* src, float s, int n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] += s * src[i];
    }
}

void softmax_rows(Tensor& x)
{
    const int cols = x.cols();
    if (cols <= 0) {
        return;
    }
    const int total = x.size();
    float* data = x.data.data();
    for (int offset = 0; offset + cols <= total; offset += cols) {
        float* row = data + offset;
        float max_val = row[0];
        for (int c = 1; c < cols; ++c) {
            max_val = std::max(max_val, row[c]);
        }
        if (max_val == -std::numeric_limits<float>::infinity()) {
            // All-masked row: a uniform distribution beats a row of NaNs.
            const float uniform = 1.f / static_cast<float>(cols);
            for (int c = 0; c < cols; ++c) {
                row[c] = uniform;
            }
            continue;
        }
        float sum = 0.f;
        for (int c = 0; c < cols; ++c) {
            row[c] = std::exp(row[c] - max_val);
            sum += row[c];
        }
        const float inv = 1.f / sum;
        for (int c = 0; c < cols; ++c) {
            row[c] *= inv;
        }
    }
}

}  // namespace ps
