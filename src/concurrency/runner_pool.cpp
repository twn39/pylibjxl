#include "concurrency/runner_pool.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace pylibjxl {

size_t effective_cores() {
#ifdef __APPLE__
  int nperflevels = 0;
  size_t sz = sizeof(nperflevels);
  if (sysctlbyname("hw.nperflevels", &nperflevels, &sz, nullptr, 0) == 0 && nperflevels >= 2) {
    // Exclude the final efficiency-core tier so barriered fork-join work avoids E-core stragglers
    size_t perf_cores = 0;
    for (int level = 0; level < nperflevels - 1; ++level) {
      int level_cores = 0;
      size_t lsz = sizeof(level_cores);
      std::string key = "hw.perflevel" + std::to_string(level) + ".physicalcpu";
      if (sysctlbyname(key.c_str(), &level_cores, &lsz, nullptr, 0) == 0 && level_cores > 0) {
        perf_cores += static_cast<size_t>(level_cores);
      }
    }
    if (perf_cores > 0) {
      return perf_cores;
    }
  }
#endif
  return std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
}

size_t suggest_threads(uint64_t xsize, uint64_t ysize) {
  // libjxl returns 0 for images smaller than one 256x256 group; clamp to [1, effective_cores()]
  size_t threads = JxlResizableParallelRunnerSuggestThreads(xsize, ysize);
  return std::clamp<size_t>(threads, 1, effective_cores());
}

RunnerPool::RunnerPool(size_t pool_size,
                       size_t threads_per_runner,
                       std::chrono::milliseconds idle_timeout)
    : idle_timeout_(idle_timeout) {
  size_t cores = effective_cores();
  if (threads_per_runner == 0 && pool_size == 0) {
    // Auto-balance: 2..4 threads per runner keeps single-image latency low while filling all
    // P-cores under batch load
    threads_per_runner_ = std::min(cores, std::clamp<size_t>(cores / 2, 2, 4));
    max_pool_size_ = std::max<size_t>(1, cores / threads_per_runner_);
  } else if (pool_size == 0) {
    threads_per_runner_ = threads_per_runner;
    max_pool_size_ = std::max<size_t>(1, cores / threads_per_runner_);
  } else if (threads_per_runner == 0) {
    max_pool_size_ = pool_size;
    threads_per_runner_ = std::max<size_t>(1, cores / max_pool_size_);
  } else {
    max_pool_size_ = pool_size;
    threads_per_runner_ = threads_per_runner;
  }

  // Pre-allocate 1 runner eagerly so single-operation tasks have zero warm-up latency
  JxlRunnerPtr runner(JxlResizableParallelRunnerCreate(nullptr));
  if (runner != nullptr) {
    JxlResizableParallelRunnerSetThreads(runner.get(), threads_per_runner_);
    pool_.push_back({std::move(runner), std::chrono::steady_clock::now()});
    total_created_ = 1;
  }
}

void RunnerPool::reap_idle_runners_locked(std::chrono::steady_clock::time_point now) {
  if (pool_.size() <= 1 || idle_timeout_.count() <= 0) {
    return;
  }
  // Keep at least 1 warm runner, reap idle runners beyond index 0 that exceed idle_timeout_
  auto it = std::remove_if(pool_.begin() + 1, pool_.end(), [&](const PooledRunner &item) {
    if (now - item.last_used > idle_timeout_) {
      --total_created_;
      return true;
    }
    return false;
  });
  pool_.erase(it, pool_.end());
}

JxlRunnerPtr RunnerPool::acquire(std::optional<std::chrono::milliseconds> timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (closed_) {
    throw std::runtime_error("Cannot use a closed JXL codec");
  }
  auto now = std::chrono::steady_clock::now();
  reap_idle_runners_locked(now);

  if (!pool_.empty()) {
    JxlRunnerPtr runner = std::move(pool_.back().runner);
    pool_.pop_back();
    return runner;
  }

  // Lazily scale up if below max_pool_size_
  if (total_created_ < max_pool_size_) {
    JxlRunnerPtr runner(JxlResizableParallelRunnerCreate(nullptr));
    if (runner == nullptr) {
      throw std::runtime_error("JxlResizableParallelRunnerCreate failed");
    }
    JxlResizableParallelRunnerSetThreads(runner.get(), threads_per_runner_);
    ++total_created_;
    return runner;
  }

  // Pool capacity reached: wait for a runner to be released or pool closure
  if (timeout.has_value()) {
    bool woke = cv_.wait_for(lock, *timeout, [this] { return closed_ || !pool_.empty(); });
    if (!woke) {
      throw CodecTimeoutError("RunnerPool acquisition timed out after " +
                              std::to_string(timeout->count()) + "ms");
    }
  } else {
    cv_.wait(lock, [this] { return closed_ || !pool_.empty(); });
  }

  if (closed_) {
    throw std::runtime_error("Cannot use a closed JXL codec");
  }

  JxlRunnerPtr runner = std::move(pool_.back().runner);
  pool_.pop_back();
  return runner;
}

void RunnerPool::release(JxlRunnerPtr runner) {
  if (runner == nullptr) {
    return;
  }
  {
    const std::scoped_lock lock(mutex_);
    if (closed_) {
      // Destroy runner after unlocking mutex_ rather than re-pooling into a closed pool
      return;
    }
    pool_.push_back({std::move(runner), std::chrono::steady_clock::now()});
  }
  cv_.notify_one();
}

void RunnerPool::clear() {
  std::vector<PooledRunner> to_destroy;
  {
    const std::scoped_lock lock(mutex_);
    closed_ = true;
    to_destroy.swap(pool_);
    total_created_ = 0;
  }
  cv_.notify_all();
}

bool RunnerPool::closed() const {
  const std::scoped_lock lock(mutex_);
  return closed_;
}

size_t RunnerPool::pool_size() const {
  const std::scoped_lock lock(mutex_);
  return max_pool_size_;
}

size_t RunnerPool::total_runners() const {
  const std::scoped_lock lock(mutex_);
  return total_created_;
}

size_t RunnerPool::available_runners() const {
  const std::scoped_lock lock(mutex_);
  return pool_.size();
}

size_t RunnerPool::in_use_runners() const {
  const std::scoped_lock lock(mutex_);
  return total_created_ >= pool_.size() ? (total_created_ - pool_.size()) : 0;
}

size_t RunnerPool::threads_per_runner() const {
  const std::scoped_lock lock(mutex_);
  return threads_per_runner_;
}

RunnerGuard::RunnerGuard(RunnerPool &pool, std::optional<std::chrono::milliseconds> timeout)
    : pool_(pool), runner_(pool.acquire(timeout)) {}

RunnerGuard::~RunnerGuard() {
  try {
    pool_.release(std::move(runner_));
  } catch (...) { // NOLINT(bugprone-empty-catch)
  }
}

void *RunnerGuard::get() const {
  return runner_.get();
}

namespace {
// Global runner pool for free functions (lazily initialized).
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::unique_ptr<RunnerPool> g_pool;
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::once_flag g_pool_init_flag;
} // namespace

RunnerPool &global_pool() {
  std::call_once(g_pool_init_flag, [] {
    // Auto-balanced: uses default (0, 0) which splits cores between pool_size and tpr
    g_pool = std::make_unique<RunnerPool>();
  });
  return *g_pool;
}

} // namespace pylibjxl
