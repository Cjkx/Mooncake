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

// A torch_tpu pointer carries its LOGICAL device in bits 63:58, which is the
// number torch_tpu exposes as tensor.device.index. On a C2C grid that is not
// the physical chip: torch_tpu resolves it through tpuSetDevice() in
// libtpurt, while Mooncake only links libtpuv7_rt, whose tpuRtSetDevice()
// takes the PHYSICAL chip. Passing a logical index there silently registers a
// different chip, so a device index is always translated through the
// runtime's host-to-device map (tpuGetHostToDeviceMap, the same lookup SCCL
// does in sccl/src/rdma.cpp) before a chip is selected.
struct Runtime {
    using Get = int (*)(int *);
    using Set = int (*)(int);
    using Map = int (*)(int *, const int **);
    Get get_fd = nullptr;
    Get get_device = nullptr;
    Set set_device = nullptr;
    Map host_to_device = nullptr;  // tpuGetHostToDeviceMap (libtpurt)

    // fd of a PHYSICAL chip. physical == -1 keeps the current device.
    int borrowFd(int physical) const {
        if (!get_fd || physical < -1) return -1;
        int fd = -1;
        if (physical == -1) return get_fd(&fd) == 0 && fd >= 0 ? fd : -1;
        if (!get_device || !set_device) return -1;
        int previous = -1;
        // A fresh thread may not yet have a device to restore.
        if (get_device(&previous) != 0) previous = -1;
        if (previous != physical && set_device(physical) != 0) return -1;
        int current = -1;
        const bool ok = get_device(&current) == 0 && current == physical &&
                        get_fd(&fd) == 0 && fd >= 0;
        if (previous >= 0 && previous != physical && set_device(previous) != 0)
            return -1;
        return ok ? fd : -1;
    }

    // Physical chip of a LOGICAL device index, or -1 when it cannot be
    // resolved. A device index is never taken for a chip number as it is.
    int physicalOf(int logical) const {
        if (logical < 0 || !host_to_device) return -1;
        int count = 0;
        const int *map = nullptr;
        if (host_to_device(&count, &map) != 0 || !map || count <= 0) return -1;
        if (logical >= count || map[logical] < 0) return -1;
        return map[logical];
    }
};
}  // namespace mooncake::tpu
