#pragma once

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <cstddef>
#include <cstdint>

namespace mooncake::tpu {
constexpr uintptr_t kOffsetMask = (uintptr_t{1} << 55) - 1;

inline bool validRange(uintptr_t addr, size_t length) {
    return addr && length && length <= UINTPTR_MAX - addr &&
           length <= kOffsetMask + 1 - (addr & kOffsetMask);
}

enum class Mode { Legacy, ByAddress, Invalid };

inline Mode selectMode(const std::string &requested,
                       const std::string &parameter) {
    if (requested == "legacy") return Mode::Legacy;
    const bool enabled = parameter == "Y" || parameter == "1";
    if (requested == "auto") return enabled ? Mode::ByAddress : Mode::Legacy;
    if (requested == "by_addr" && enabled) return Mode::ByAddress;
    return Mode::Invalid;
}

inline Mode registrationMode() {
    const char *requested = std::getenv("MC_TPU_REG_MODE");
    std::ifstream param("/sys/module/sgcard/parameters/rdma_peer_by_addr");
    std::string value;
    param >> value;
    return selectMode(requested ? requested : "auto", value);
}

inline const char *lockPath() {
    const char *path = std::getenv("MC_TPU_REG_LOCK_PATH");
    return path ? path : "/tmp/rdma_gpu_reg.lock";
}

// Legacy sgcard remembers only the latest mmap per chip. Use rdma_rt's
// lock inode across processes (bind-mount it into every cooperating container).
// Never unlink the file: waiting processes must keep locking the same inode.
class RegistrationGuard {
   public:
    explicit RegistrationGuard(
        Mode mode, const char *path = lockPath(),
        std::chrono::milliseconds timeout = std::chrono::seconds(60))
        : local_(processMutex(), std::defer_lock) {
        if (mode == Mode::ByAddress) return;
        if (mode != Mode::Legacy || !path || path[0] != '/') {
            error_ = EINVAL;
            return;
        }
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        if (!local_.try_lock_until(deadline)) {
            error_ = ETIMEDOUT;
            return;
        }
        fd_ = open(path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK,
                   0660);
        if (fd_ < 0) {
            error_ = errno;
            return;
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            error_ = errno;
            return;
        }
        if (!S_ISREG(st.st_mode) || st.st_nlink != 1 ||
            (st.st_uid != geteuid() && st.st_uid != 0)) {
            error_ = EACCES;
            return;
        }
        while (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (errno != EINTR && errno != EWOULDBLOCK) {
                error_ = errno;
                return;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                error_ = ETIMEDOUT;
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    ~RegistrationGuard() {
        // Each guard opens its own file description. Closing it releases flock.
        if (fd_ >= 0) close(fd_);
    }
    RegistrationGuard(const RegistrationGuard &) = delete;
    RegistrationGuard &operator=(const RegistrationGuard &) = delete;
    int error() const { return error_; }

   private:
    static std::timed_mutex &processMutex() {
        static std::timed_mutex mutex;
        return mutex;
    }
    std::unique_lock<std::timed_mutex> local_;
    int fd_ = -1;
    int error_ = 0;
};

// The runtime selects devices per thread. Resolve its borrowed fd once on
// the caller, not in NIC workers, including when chip == -1 (current device).
struct Runtime {
    using Get = int (*)(int *);
    using Set = int (*)(int);
    Get get_fd = nullptr;
    Get get_device = nullptr;
    Set set_device = nullptr;

    int borrowFd(int chip) const {
        if (!get_fd || chip < -1) return -1;
        int fd = -1;
        if (chip == -1) return get_fd(&fd) == 0 ? fd : -1;
        if (!get_device || !set_device) return -1;
        int previous = -1;
        // A fresh thread may not yet have a device to restore.
        if (get_device(&previous) != 0) previous = -1;
        if (previous != chip && set_device(chip) != 0) return -1;
        int current = -1;
        const bool ok =
            get_device(&current) == 0 && current == chip && get_fd(&fd) == 0;
        if (previous >= 0 && previous != chip && set_device(previous) != 0)
            return -1;
        return ok ? fd : -1;
    }
};
}  // namespace mooncake::tpu
