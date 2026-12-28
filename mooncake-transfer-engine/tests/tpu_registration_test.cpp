#include <gtest/gtest.h>
#include <sys/wait.h>
#include <thread>

#include "../src/transport/rdma_transport/tpu_registration.h"

namespace {
using mooncake::tpu::Runtime;
using mooncake::tpu::validRange;
thread_local int current_chip = -1;
const Runtime runtime{[](int *fd) {
                          *fd = 100 + current_chip;
                          return current_chip == 8 ? -1 : 0;
                      },
                      [](int *chip) {
                          *chip = current_chip;
                          return current_chip < 0 ? -1 : 0;
                      },
                      [](int chip) {
                          current_chip = chip;
                          return 0;
                      }};

TEST(TpuRegistration, RestoresDeviceOnSuccessAndFailure) {
    current_chip = 2;
    EXPECT_EQ(runtime.borrowFd(1), 101);
    EXPECT_EQ(current_chip, 2);
    EXPECT_EQ(runtime.borrowFd(8), -1);
    EXPECT_EQ(current_chip, 2);
    EXPECT_EQ(runtime.borrowFd(-1), 102);
    EXPECT_EQ(runtime.borrowFd(-2), -1);
    EXPECT_EQ(Runtime{}.borrowFd(0), -1);
}

TEST(TpuRegistration, RejectsSilentWrongDevice) {
    current_chip = 0;
    auto broken = runtime;
    broken.set_device = [](int) { return 0; };
    EXPECT_EQ(broken.borrowFd(1), -1);
}

TEST(TpuRegistration, ConcurrentCallersKeepTheirDevice) {
    auto run = [](int chip) {
        current_chip = chip;
        int fd = runtime.borrowFd(chip + 1);
        EXPECT_EQ(current_chip, chip);
        std::thread worker([fd, chip] { EXPECT_EQ(fd, 101 + chip); });
        worker.join();
    };
    std::thread a(run, 0), b(run, 1);
    a.join();
    b.join();
}

TEST(TpuRegistration, LargeAndUnalignedRangesStayWithinChip) {
    constexpr uintptr_t addr = 0x04000001a0000003ULL;
    EXPECT_TRUE(validRange(addr, size_t{8} << 30));
    EXPECT_FALSE(validRange(addr, 0));
    EXPECT_FALSE(validRange(0, 1));
    EXPECT_TRUE(validRange(mooncake::tpu::kOffsetMask, 1));
    EXPECT_FALSE(validRange(mooncake::tpu::kOffsetMask, 2));
    EXPECT_FALSE(validRange(UINTPTR_MAX - 1, 2));
}
using mooncake::tpu::Mode;
using mooncake::tpu::RegistrationGuard;
using mooncake::tpu::selectMode;
using namespace std::chrono_literals;

TEST(TpuRegistration, OnlyExplicitDriverSupportAllowsByAddress) {
    for (auto value : {"", "N", "0", "unknown"}) {
        EXPECT_EQ(selectMode("auto", value), Mode::Legacy);
        EXPECT_EQ(selectMode("by_addr", value), Mode::Invalid);
    }
    EXPECT_EQ(selectMode("auto", "1"), Mode::ByAddress);
    EXPECT_EQ(selectMode("by_addr", "Y"), Mode::ByAddress);
    EXPECT_EQ(selectMode("legacy", "Y"), Mode::Legacy);
    EXPECT_EQ(selectMode("typo", "Y"), Mode::Invalid);
    EXPECT_EQ(RegistrationGuard(Mode::ByAddress, "/dev/null").error(), 0);
    EXPECT_NE(RegistrationGuard(Mode::Legacy, "/dev/null").error(), 0);
    EXPECT_EQ(RegistrationGuard(Mode::Legacy, "relative").error(), EINVAL);
}

TEST(TpuRegistration, SerializesThreadsAndReleasesAfterFailure) {
    char path[] = "/tmp/mc-tpu-test-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    {
        RegistrationGuard guard(Mode::Legacy, path);
        ASSERT_EQ(guard.error(), 0);
        std::thread contender([&] {
            EXPECT_EQ(RegistrationGuard(Mode::Legacy, path, 20ms).error(),
                      ETIMEDOUT);
        });
        contender.join();
        EXPECT_EQ(flock(fd, LOCK_EX | LOCK_NB), -1);
        EXPECT_EQ(errno, EWOULDBLOCK);
    }
    EXPECT_EQ(flock(fd, LOCK_EX | LOCK_NB), 0);
    EXPECT_EQ(RegistrationGuard(Mode::Legacy, path, 20ms).error(), ETIMEDOUT);
    close(fd);
    EXPECT_EQ(RegistrationGuard(Mode::Legacy, path).error(), 0);
    unlink(path);
}

TEST(TpuRegistration, ProcessExitReleasesFileLock) {
    char path[] = "/tmp/mc-tpu-exit-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (!pid) {
        RegistrationGuard guard(Mode::Legacy, path);
        _exit(guard.error() ? 1 : 0);
    }
    int status;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    EXPECT_EQ(RegistrationGuard(Mode::Legacy, path, 100ms).error(), 0);
    unlink(path);
}

// The grid reported upstream: device 2 lives on physical chip 18, while
// device 0 is the identity. Registering by device index must reach the chip
// the map names, never the chip of the same number.
constexpr int kDeviceToPhysical[] = {0, 9, 18, 3};
constexpr int kMapCount = 4;
int fakeHostToDeviceMap(int *count, const int **map) {
    *count = kMapCount;
    *map = kDeviceToPhysical;
    return 0;
}
Runtime mappedRuntime() {
    Runtime rt = runtime;
    rt.host_to_device = fakeHostToDeviceMap;
    return rt;
}

TEST(TpuRegistration, DeviceIndexSelectsItsPhysicalChip) {
    const auto rt = mappedRuntime();
    EXPECT_EQ(rt.physicalOf(2), 18);
    EXPECT_EQ(rt.physicalOf(0), 0);
    current_chip = 0;
    EXPECT_EQ(rt.borrowFd(rt.physicalOf(2)), 118);
    EXPECT_EQ(current_chip, 0);
}

TEST(TpuRegistration, DeviceIndexIsNeverTakenForAChipNumber) {
    // No map: a device index cannot be resolved, so it is refused rather
    // than used as a physical chip (that is the upstream failure).
    EXPECT_EQ(runtime.physicalOf(0), -1);
    EXPECT_EQ(runtime.physicalOf(2), -1);
    // A map that is present but unusable must not fall back to a guess.
    Runtime broken = mappedRuntime();
    broken.host_to_device = [](int *count, const int **map) {
        *count = kMapCount;
        *map = nullptr;
        return 0;
    };
    EXPECT_EQ(broken.physicalOf(1), -1);
    // Out of range.
    EXPECT_EQ(mappedRuntime().physicalOf(-1), -1);
    EXPECT_EQ(mappedRuntime().physicalOf(kMapCount), -1);
}

TEST(TpuRegistration, CurrentDeviceNeedsNoMap) {
    // -1 means the caller's current device, which torch_tpu has already
    // selected; it works without a map and leaves that device selected.
    current_chip = 7;
    EXPECT_EQ(runtime.borrowFd(-1), 107);
    EXPECT_EQ(current_chip, 7);
}
}  // namespace
