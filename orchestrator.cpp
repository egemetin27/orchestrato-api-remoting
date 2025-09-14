// g++ -std=c++20 orchestrator.cpp -o orchestrator -lpthread /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
// (or install libnvidia-ml-dev and link with -lnvidia-ml)
//
// Requires: NVML headers (from NVIDIA driver or CUDA toolkit) and nlohmann/json (header-only).
//   sudo apt-get install -y nlohmann-json3-dev
//
// Run (dev): sudo -E ./orchestrator

#include "json.hpp"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <nvml.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

// ---------- logging -----------------------------------------------------------
static void logf(const char *lvl, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[%s] ", lvl);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}
#define LOGI(...) logf("INFO", __VA_ARGS__)
#define LOGE(...) logf("ERR", __VA_ARGS__)
// trace logging (opt-in via --trace)
static bool g_trace = false;
#define LOGD(...)                                                                                                           \
    do {                                                                                                                    \
        if (g_trace)                                                                                                        \
            logf("TRACE", __VA_ARGS__);                                                                                     \
    } while (0)
#define TRACE_FN() LOGD("enter %s", __func__)

// ---------- config ------------------------------------------------------------
struct VmConfig {
    std::string vm_id;         // e.g., "vm-123"
    std::string uds_path_base; // e.g., "/run/mege-fc/vm-123.vsock"
    uint32_t control_port = 7000;
    uint32_t data_port_base = 7101;
};

struct ProcHandle {
    pid_t pid = -1;
};

struct Assignment {
    std::string mig_uuid;
    uint32_t data_port;
    ProcHandle server;
};

static std::vector<VmConfig> VMS = {
        {"vm-123", "./vm-123.vsock", 7000, 7101},
        // add more VMs as needed
};

// ---------- Firecracker UDS helpers ------------------------------------------
static inline std::string uds_for(const VmConfig &vm, uint32_t port) {
    TRACE_FN();
    return vm.uds_path_base + "_" + std::to_string(port);
}

static int make_unix_server(const std::string &path) {
    TRACE_FN();
    ::unlink(path.c_str());
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        perror("socket");
        return -1;
    }

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        LOGE("UNIX path too long: %s", path.c_str());
        ::close(fd);
        return -1;
    }
    strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);

    if (::bind(fd, (sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 64) < 0) {
        perror("listen");
        ::close(fd);
        return -1;
    }
    ::chmod(path.c_str(), 0600);
    return fd;
}

static int accept_client(int server_fd) {
    TRACE_FN();
    return ::accept4(server_fd, nullptr, nullptr, SOCK_CLOEXEC);
}

// ---------- NVML MIG wrapper (H100 94GB tuned) -------------------------------
class NvmlMig {
  public:
    NvmlMig() {
        TRACE_FN();
        auto st = nvmlInit_v2();
        if (st != NVML_SUCCESS)
            throw std::runtime_error(std::string("nvmlInit_v2 failed: ") + nvmlErrorString(st));
    }
    ~NvmlMig() {
        TRACE_FN();
        nvmlShutdown();
    }

    // Enable MIG on a GPU (Hopper: dynamic; mode not persisted across reboot).
    bool enableMigOnGpu(unsigned gpu_index) {
        TRACE_FN();
        nvmlDevice_t dev;
        NVML_CHECK(nvmlDeviceGetHandleByIndex_v2(gpu_index, &dev));

        unsigned int cur = 0, pend = 0;
        NVML_CHECK(nvmlDeviceGetMigMode(dev, &cur, &pend));
        if (cur == NVML_DEVICE_MIG_ENABLE) {
            LOGI("GPU %u: MIG already enabled", gpu_index);
            return true;
        }

        nvmlReturn_t activationStatus = NVML_SUCCESS;
        NVML_CHECK(nvmlDeviceSetMigMode(dev, NVML_DEVICE_MIG_ENABLE, &activationStatus));
        if (activationStatus != NVML_SUCCESS) {
            LOGE("GPU %u: MIG enable activation status: %s", gpu_index, nvmlErrorString(activationStatus));
            return false;
        }
        LOGI("GPU %u: MIG enable requested", gpu_index);
        return true;
    }

    // -------- H100 94GB Profile Catalog ----------
    // We map by "slice count" (1/2/3/4/7) and publish labeled sizes for H100 94GB.
    // Memory labels are NVIDIA's marketing sizes; usable GiB is slightly lower.
    struct Profile {
        unsigned slices;      // 1,2,3,4,7
        unsigned memGB_label; // 12,24,47,94 (for H100 94GB PCIe)
        unsigned giProfileId; // NVML_GPU_INSTANCE_PROFILE_*_SLICE
        unsigned ciProfileId; // NVML_COMPUTE_INSTANCE_PROFILE_*_SLICE
        const char *name;     // "1g.12gb", etc.
    };

    static const std::vector<Profile> &h100_94gb_profiles() {
        TRACE_FN();
        static const std::vector<Profile> k = {
                {1, 12, NVML_GPU_INSTANCE_PROFILE_1_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_1_SLICE, "1g.12gb"},
                {2, 24, NVML_GPU_INSTANCE_PROFILE_2_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_2_SLICE, "2g.24gb"},
                {3, 47, NVML_GPU_INSTANCE_PROFILE_3_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_3_SLICE, "3g.47gb"},
                {4, 47, NVML_GPU_INSTANCE_PROFILE_4_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_4_SLICE, "4g.47gb"},
                {7, 94, NVML_GPU_INSTANCE_PROFILE_7_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_7_SLICE, "7g.94gb"},
        };
        return k;
    }

    // Pick the smallest profile whose labeled size >= reqGB.
    const Profile &chooseProfile(unsigned reqGB) const {
        TRACE_FN();
        auto &cat = h100_94gb_profiles();
        // default to the largest (7g.94gb)
        size_t best = cat.size() - 1;
        for (size_t i = 0; i < cat.size(); ++i) {
            if (cat[i].memGB_label >= reqGB) {
                best = i;
                break;
            }
        }
        return cat[best];
    }

    // Create GI+CI for requested size (in GiB label). Returns MIG UUID string.
    // Also returns the created GI/CI handles for later teardown.
    std::string allocateMig(unsigned gpu_index, unsigned reqGB, nvmlGpuInstance_t *outGi, nvmlComputeInstance_t *outCi) {
        TRACE_FN();
        nvmlDevice_t dev;
        NVML_CHECK(nvmlDeviceGetHandleByIndex_v2(gpu_index, &dev));

        const Profile &p = chooseProfile(reqGB);
        LOGI("Allocating profile %s (slices=%u)", p.name, p.slices);

        // Create GPU Instance (GI)
        nvmlGpuInstance_t gi{};
        NVML_CHECK(nvmlDeviceCreateGpuInstance(dev, p.giProfileId, &gi));

        // Create Compute Instance (CI) matching the GI slice count
        nvmlComputeInstance_t ci{};
        NVML_CHECK(nvmlGpuInstanceCreateComputeInstance(gi, p.ciProfileId, &ci));

        // Resolve MIG device UUID by matching GI/CI IDs.
        // 1) Query ids of created GI/CI
        unsigned giId = 0, ciId = 0;
        {
            nvmlGpuInstanceInfo_t giInfo{};
            NVML_CHECK(nvmlGpuInstanceGetInfo(gi, &giInfo));
            giId = giInfo.id;
            nvmlComputeInstanceInfo_t ciInfo{};
            NVML_CHECK(nvmlComputeInstanceGetInfo(ci, &ciInfo));
            ciId = ciInfo.id;
        }

        // 2) Iterate MIG device handles on parent GPU and match ids
        char uuid[80] = {0};
        unsigned max = 0;
        NVML_CHECK(nvmlDeviceGetMaxMigDeviceCount(dev, &max));
        bool found = false;
        for (unsigned i = 0; i < max && !found; i++) {
            nvmlDevice_t migDev{};
            if (nvmlDeviceGetMigDeviceHandleByIndex(dev, i, &migDev) != NVML_SUCCESS)
                continue;
            unsigned gId = 0, cId = 0;
            if (nvmlDeviceGetGpuInstanceId(migDev, &gId) != NVML_SUCCESS)
                continue;
            if (nvmlDeviceGetComputeInstanceId(migDev, &cId) != NVML_SUCCESS)
                continue;
            if (gId == giId && cId == ciId) {
                NVML_CHECK(nvmlDeviceGetUUID(migDev, uuid, sizeof(uuid)));
                found = true;
            }
        }
        if (!found) {
            // Best-effort: clean up and fail
            nvmlComputeInstanceDestroy(ci);
            nvmlGpuInstanceDestroy(gi);
            throw std::runtime_error("failed to map GI/CI to MIG UUID");
        }

        if (outGi)
            *outGi = gi;
        if (outCi)
            *outCi = ci;
        LOGI("Allocated %s => MIG UUID %s", p.name, uuid);
        return std::string(uuid);
    }

    void destroyMig(nvmlGpuInstance_t gi, nvmlComputeInstance_t ci) {
        TRACE_FN();
        nvmlReturn_t st = nvmlComputeInstanceDestroy(ci);
        if (st == NVML_ERROR_IN_USE) {
            LOGE("CI in use; retry later");
            return;
        }
        NVML_CHECK(st);
        st = nvmlGpuInstanceDestroy(gi);
        if (st != NVML_SUCCESS && st != NVML_ERROR_IN_USE)
            NVML_CHECK(st);
    }

  private:
    static void NVML_CHECK(nvmlReturn_t st) {
        TRACE_FN();
        if (st != NVML_SUCCESS) {
            throw std::runtime_error(std::string("NVML error: ") + nvmlErrorString(st));
        }
    }
};

// ---------- process launch (cuda_server) -------------------------------------
static ProcHandle spawn_cuda_server(const VmConfig &vm, uint32_t data_port, const std::string &mig_uuid) {
    TRACE_FN();
    std::string udsPath = uds_for(vm, data_port);

    std::vector<char *> argv;
    std::string exe = "./cuda_server";
    std::string argUds = "--uds=" + udsPath;
    argv.push_back(exe.data());
    argv.push_back((char *)argUds.c_str());
    argv.push_back(nullptr);

    // Inject CUDA_VISIBLE_DEVICES=MIG-<UUID> to pin the server to the slice
    std::vector<std::string> envKVs;
    envKVs.emplace_back("CUDA_VISIBLE_DEVICES=" + mig_uuid);
    // (add other needed envs here)
    std::vector<char *> envp;
    for (auto &s : envKVs)
        envp.push_back(s.data());
    envp.push_back(nullptr);

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    pid_t pid = -1;
    int rc = posix_spawnp(&pid, exe.c_str(), &fa, /*attr*/ nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) {
        LOGE("posix_spawn cuda_server failed: %s", strerror(rc));
        return {};
    }
    LOGI("spawned cuda_server pid=%d MIG=%s uds=%s", pid, mig_uuid.c_str(), udsPath.c_str());
    return {.pid = pid};
}

static void reap_children() {
    TRACE_FN();
    int status = 0;
    pid_t p;
    while ((p = ::waitpid(-1, &status, WNOHANG)) > 0) {
        LOGI("reaped pid=%d status=%d", p, status);
    }
}

// ---------- per-VM state & control handling ----------------------------------
struct VmState {
    VmConfig cfg;
    std::mutex mu;
    uint32_t next_data_port = 0;
    std::unordered_map<int, Assignment> assignments; // key: control connection fd
    std::unordered_map<int, std::pair<nvmlGpuInstance_t, nvmlComputeInstance_t>> mig_handles;
};

static void handle_vm_client(int cfd, VmState &vm, NvmlMig &mig) {
    TRACE_FN();
    FILE *fp = fdopen(cfd, "r+");
    if (!fp) {
        ::close(cfd);
        return;
    }

    int conn_id = cfd;
    char *line = nullptr;
    size_t cap = 0;

    nvmlGpuInstance_t gi{};
    nvmlComputeInstance_t ci{};

    while (getline(&line, &cap, fp) != -1) {
        try {
            json req = json::parse(line);
            const std::string op = req.value("op", "");
            if (op == "alloc") {
                unsigned sizeGB = req.value("size_gb", 12u);
                std::string mig_uuid = mig.allocateMig(/*gpu*/ 0, sizeGB, &gi, &ci);

                uint32_t data_port;
                {
                    std::scoped_lock lk(vm.mu);
                    data_port = vm.next_data_port++;
                }

                auto server = spawn_cuda_server(vm.cfg, data_port, mig_uuid);
                {
                    std::scoped_lock lk(vm.mu);
                    vm.assignments[conn_id] = Assignment{mig_uuid, data_port, server};
                    vm.mig_handles[conn_id] = {gi, ci};
                }

                json resp = {{"status", "ok"}, {"mig_uuid", mig_uuid}, {"data_port", data_port}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);

            } else if (op == "release") {
                std::scoped_lock lk(vm.mu);
                auto it = vm.assignments.find(conn_id);
                if (it != vm.assignments.end()) {
                    if (it->second.server.pid > 0)
                        kill(it->second.server.pid, SIGTERM);
                    reap_children();
                    auto mh = vm.mig_handles[conn_id];
                    mig.destroyMig(mh.first, mh.second);
                    vm.assignments.erase(it);
                    vm.mig_handles.erase(conn_id);
                }
                json resp = {{"status", "ok"}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);

            } else if (op == "resize") {
                unsigned sizeGB = req.value("size_gb", 24u);

                { // stop server
                    std::scoped_lock lk(vm.mu);
                    auto it = vm.assignments.find(conn_id);
                    if (it != vm.assignments.end() && it->second.server.pid > 0)
                        kill(it->second.server.pid, SIGTERM);
                }
                reap_children();

                { // destroy old MIG
                    std::scoped_lock lk(vm.mu);
                    auto mh = vm.mig_handles[conn_id];
                    mig.destroyMig(mh.first, mh.second);
                    vm.assignments.erase(conn_id);
                    vm.mig_handles.erase(conn_id);
                }

                // allocate new MIG and server
                std::string mig_uuid = mig.allocateMig(/*gpu*/ 0, sizeGB, &gi, &ci);
                uint32_t data_port;
                {
                    std::scoped_lock lk(vm.mu);
                    data_port = vm.next_data_port++;
                }
                auto server = spawn_cuda_server(vm.cfg, data_port, mig_uuid);
                {
                    std::scoped_lock lk(vm.mu);
                    vm.assignments[conn_id] = Assignment{mig_uuid, data_port, server};
                    vm.mig_handles[conn_id] = {gi, ci};
                }

                json resp = {{"status", "ok"}, {"mig_uuid", mig_uuid}, {"data_port", data_port}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);

            } else if (op == "ping") {
                std::string s = std::string("{\"status\":\"ok\"}\n");
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);

            } else if (op == "list_profiles") {
                // Report H100 94GB profiles this orchestrator supports.
                json arr = json::array();
                for (auto &p : NvmlMig::h100_94gb_profiles()) {
                    arr.push_back({{"name", p.name}, {"slices", p.slices}, {"label_gb", p.memGB_label}});
                }
                json resp = {{"status", "ok"}, {"profiles", arr}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);

            } else {
                json resp = {{"status", "error"}, {"error", "unknown op"}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);
            }
        } catch (const std::exception &e) {
            LOGE("client handler error: %s", e.what());
            break;
        }
    }

    // connection closed: cleanup
    {
        std::scoped_lock lk(vm.mu);
        auto it = vm.assignments.find(conn_id);
        if (it != vm.assignments.end()) {
            if (it->second.server.pid > 0)
                kill(it->second.server.pid, SIGTERM);
        }
        reap_children();
        auto it2 = vm.mig_handles.find(conn_id);
        if (it2 != vm.mig_handles.end()) {
            try {
                NvmlMig().destroyMig(it2->second.first, it2->second.second);
            } catch (...) {
            }
            vm.mig_handles.erase(it2);
        }
        vm.assignments.erase(conn_id);
    }

    if (line)
        free(line);
    fclose(fp);
}

static void control_listener_thread(VmState &vm, NvmlMig &mig) {
    TRACE_FN();
    vm.next_data_port = vm.cfg.data_port_base;
    const std::string ctl_path = uds_for(vm.cfg, vm.cfg.control_port);
    int sfd = make_unix_server(ctl_path);
    if (sfd < 0) {
        LOGE("failed to bind control socket %s", ctl_path.c_str());
        return;
    }
    LOGI("[%s] control listening on %s", vm.cfg.vm_id.c_str(), ctl_path.c_str());

    while (true) {
        int cfd = accept_client(sfd);
        if (cfd < 0) {
            if (errno == EINTR)
                continue;
            perror("accept");
            break;
        }
        std::thread(handle_vm_client, cfd, std::ref(vm), std::ref(mig)).detach();
    }
}

// ---------- main --------------------------------------------------------------
int main(int argc, char **argv) {
    TRACE_FN();
    // enable trace via --trace flag
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--trace") == 0) {
            g_trace = true;
            LOGI("trace logging enabled");
        }
    }
    signal(SIGCHLD, SIG_IGN);

    try {
        NvmlMig mig;
        // Hopper: enable MIG dynamically (needs privileges). Re-run on each start.
        // mig.enableMigOnGpu(/*gpu_index*/ 0);

        // Start one control listener per VM
        std::vector<std::unique_ptr<VmState>> states;
        std::vector<std::thread> threads;
        for (const auto &v : VMS) {
            auto st = std::make_unique<VmState>();
            st->cfg = v;
            threads.emplace_back(control_listener_thread, std::ref(*st), std::ref(mig));
            states.push_back(std::move(st));
        }
        for (auto &t : threads)
            t.join();

    } catch (const std::exception &e) {
        LOGE("fatal: %s", e.what());
        return 1;
    }
    return 0;
}
