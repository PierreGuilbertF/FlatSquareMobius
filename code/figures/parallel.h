#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

inline size_t ThreadCount() { return std::max(1u, std::thread::hardware_concurrency()); }

// Calls fn(i, thread_index) for every i in [0, count), dynamically balanced
// over all hardware threads. The first exception thrown by fn is rethrown.
template <class Function>
void ParallelFor(size_t count, Function &&fn, size_t chunk = 1) {
  const size_t threads = std::min(ThreadCount(), (count + chunk - 1) / std::max<size_t>(chunk, 1));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  auto worker = [&](size_t thread) {
    try {
      for (;;) {
        const size_t begin = next.fetch_add(chunk);
        if (begin >= count)
          return;
        const size_t end = std::min(count, begin + chunk);
        for (size_t i = begin; i < end; ++i)
          fn(i, thread);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error)
        error = std::current_exception();
      next.store(count);
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 1; t < threads; ++t)
    pool.emplace_back(worker, t);
  worker(0);
  for (auto &thread : pool)
    thread.join();
  if (error)
    std::rethrow_exception(error);
}
