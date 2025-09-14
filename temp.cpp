// g++ -std=c++20 orchestrator.cpp -o orchestrator -lpthread -lnvidia-ml
// Requires: libnvidia-ml-dev (NVML headers), nlohmann/json (header-only)

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json.hpp"

#include <nvml.h>

// ---- Config -----------------------------------------------------------------

struct VmConfig {
    std::string vm_id;         // e.g., "vm-123"
    std::string uds_path_base; // e.g., "./vm-123.vsock"  (Firecracker vsock uds_path)
    uint32_t control_port = 7000;
    uint32_t data_port_base = 7101; // orchestrator will allocate incrementally per VM
};

struct ProcHandle {
    pid_t pid = -1;
};

struct Assignment {
    std::string mig_uuid; // "MIG-xxxxxxxx-...."
    uint32_t data_port;   // e.g., 7101
    ProcHandle server;
};

// Simple in-memory config; adapt to read from a file/flags if you prefer.
static std::vector<VmConfig> VMS = {
        {"vm-123", "./vm-123.vsock", 7000, 7101},
        // add more VMs here...
};

// ---- Logging ----------------------------------------------------------------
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

// ---- NVML (MIG) wrapper -----------------------------------------------------
// These are minimal, focused on what you need first. Fill the TODOs on your box.

class NvmlMig {
  public:
    NvmlMig() {
        auto st = nvmlInit_v2();
        if (st != NVML_SUCCESS)
            throw std::runtime_error("nvmlInit_v2 failed");
    }
    ~NvmlMig() { nvmlShutdown(); }

    // Enable MIG on a GPU (Hopper: no reset required; not persistent across reboot)
    // Returns true if MIG was enabled or already enabled.
    bool enableMigOnGpu(unsigned gpu_index) {
        nvmlDevice_t dev;
        NVML_CHECK(nvmlDeviceGetHandleByIndex_v2(gpu_index, &dev));

        unsigned int curMode = 0, pendingMode = 0;
        NVML_CHECK(nvmlDeviceGetMigMode(dev, &curMode, &pendingMode)); // <- FIXED types/args

        if (curMode == NVML_DEVICE_MIG_ENABLE) {
            LOGI("MIG already enabled on GPU %u", gpu_index);
            return true;
        }

        nvmlReturn_t activationStatus = NVML_SUCCESS; // <- belongs to SetMigMode
        NVML_CHECK(nvmlDeviceSetMigMode(dev, NVML_DEVICE_MIG_ENABLE, &activationStatus));

        // On Hopper, changing profiles/mode can be done dynamically (no reset), but NVML still
        // reports if a reset would be required on some platforms.
        if (activationStatus == NVML_ERROR_RESET_REQUIRED) {
            LOGI("MIG enable requested; driver indicates reset required on this platform.");
        } else if (activationStatus == NVML_ERROR_IN_USE) {
            LOGE("MIG enable failed: device in use. Drain workloads and retry.");
            return false;
        } else if (activationStatus != NVML_SUCCESS) {
            LOGE("MIG enable activation status: %s", nvmlErrorString(activationStatus));
            return false;
        }

        LOGI("MIG enable requested successfully on GPU %u", gpu_index);
        return true;
    }

    // Very simple profile picker by approximate memory (GB).
    // On H100-80GB, common profiles ~ {1g.10GB, 2g.20GB, 3g.40GB, 4g.40GB, 7g.80GB}.
    // You can refine with nvml*Profile APIs on your SKU. :contentReference[oaicite:5]{index=5}
    struct Profile {
        unsigned giProfileId; // NVML GPU Instance profile ID
        unsigned ciProfileId; // NVML Compute Instance profile ID (often 0 for default)
        unsigned memGB;       // approx memory size
        const char *name;     // human readable
    };

    // NOTE: You should query supported profiles using NVML per GPU, but this is a starter map.
    static const std::vector<Profile> &hopperProfiles() {
        static const std::vector<Profile> p = {
                {NVML_GPU_INSTANCE_PROFILE_1_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_1_SLICE, 10, "1g.10gb"},
                {NVML_GPU_INSTANCE_PROFILE_2_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_2_SLICE, 20, "2g.20gb"},
                {NVML_GPU_INSTANCE_PROFILE_3_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_3_SLICE, 40, "3g.40gb"},
                {NVML_GPU_INSTANCE_PROFILE_4_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_4_SLICE, 40, "4g.40gb"},
                {NVML_GPU_INSTANCE_PROFILE_7_SLICE, NVML_COMPUTE_INSTANCE_PROFILE_7_SLICE, 80, "7g.80gb"},
        };
        return p;
    }

    // Allocate a GI/CI on gpu_index for ~memGB; returns MIG UUID and handles.
    std::string allocateMig(unsigned gpu_index, unsigned memGB, nvmlGpuInstance_t *outGi = nullptr,
                            nvmlComputeInstance_t *outCi = nullptr) {
        nvmlDevice_t dev;
        NVML_CHECK(nvmlDeviceGetHandleByIndex_v2(gpu_index, &dev));

        // Pick profile ~memGB (best-fit)
        const Profile *best = nullptr;
        for (auto &p : hopperProfiles()) {
            if (!best || (p.memGB >= memGB && p.memGB < best->memGB))
                best = &p;
        }
        if (!best)
            throw std::runtime_error("no MIG profile available");

        // Create GPU Instance
        nvmlGpuInstanceProfileInfo_t giInfo{};
        // Optional: nvmlDeviceGetGpuInstanceProfileInfo(dev, best->giProfileId, &giInfo); // query placement.
        // :contentReference[oaicite:6]{index=6}

        nvmlGpuInstance_t gi;
        NVML_CHECK(nvmlDeviceCreateGpuInstance(dev, best->giProfileId, &gi));

        // Create Compute Instance
        nvmlComputeInstance_t ci;
        nvmlComputeInstanceProfileInfo_t ciInfo{};
        NVML_CHECK(nvmlGpuInstanceCreateComputeInstance(gi, best->ciProfileId, &ci));

        // Get MIG device handle (maps to compute instance) then its UUID.
        nvmlDevice_t migDev;
        // Approach: enumerate MIG devices and match by GI/CI IDs, or use newer helper if available.
        // :contentReference[oaicite:7]{index=7} Minimal path: loop nvmlDeviceGetMaxMigDeviceCount +
        // nvmlDeviceGetMigDeviceHandleByIndex and match compute instance IDs.
        unsigned max = 0;
        NVML_CHECK(nvmlDeviceGetMaxMigDeviceCount(dev, &max));
        for (unsigned i = 0; i < max; i++) {
            if (nvmlDeviceGetMigDeviceHandleByIndex(dev, i, &migDev) != NVML_SUCCESS)
                continue;
            nvmlComputeInstance_t ci2;
            nvmlGpuInstance_t gi2;
            if (nvmlDeviceGetGpuInstanceId(migDev, &/*id*/ i) != NVML_SUCCESS) {
            }
            // Fallback: directly get UUID and trust first new device (simple demo).
            // You should instead match GI/CI ids via nvmlDeviceGetGpuInstanceId() & nvmlDeviceGetComputeInstanceId().
            char uuid[80];
            NVML_CHECK(nvmlDeviceGetUUID(migDev, uuid, sizeof(uuid)));
            if (outGi)
                *outGi = gi;
            if (outCi)
                *outCi = ci;
            return std::string(uuid);
        }
        throw std::runtime_error("failed to find MIG device UUID after creation");
    }

    // Destroy CI (and optionally GI if empty).
    void destroyMig(nvmlGpuInstance_t gi, nvmlComputeInstance_t ci) {
        auto st = nvmlComputeInstanceDestroy(ci);
        if (st == NVML_ERROR_IN_USE) {
            LOGE("CI in use; retry later"); // you may backoff/retry.
            return;
        }
        NVML_CHECK(st);
        // Try to destroy GI; if other CIs exist, this will fail with IN_USE.
        st = nvmlGpuInstanceDestroy(gi);
        if (st != NVML_SUCCESS && st != NVML_ERROR_IN_USE)
            NVML_CHECK(st);
    }

  private:
    static void NVML_CHECK(nvmlReturn_t st) {
        if (st != NVML_SUCCESS) {
            throw std::runtime_error(std::string("NVML error: ") + nvmlErrorString(st));
        }
    }
};

// ---- UNIX stream (host side of vsock mapping) --------------------------------
// Firecracker maps guest (cid=2, port=P) to host UNIX path: uds_path_base + "_" + P.
// :contentReference[oaicite:8]{index=8}

int make_unix_server(const std::string &path) {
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
    // Set permissions so only root/orchestrator user can access
    ::chmod(path.c_str(), 0600);
    return fd;
}

int accept_client(int server_fd) { return ::accept4(server_fd, nullptr, nullptr, SOCK_CLOEXEC); }

// ---- Simple JSON line protocol ----------------------------------------------

using json = nlohmann::json;

struct VmState {
    VmConfig cfg;
    std::mutex mu;
    uint32_t next_data_port;
    // map: connection_id -> assignment
    std::unordered_map<int, Assignment> assignments;
    // Keep GI/CI to allow cleanup
    std::unordered_map<int, std::pair<nvmlGpuInstance_t, nvmlComputeInstance_t>> mig_handles;
};

std::string uds_for(const VmConfig &vm, uint32_t port) { return vm.uds_path_base + "_" + std::to_string(port); }

ProcHandle spawn_cuda_server(const VmConfig &vm, uint32_t data_port, const std::string &mig_uuid) {
    // Orchestrator ensures the server will bind to ./<vm>.vsock_<data_port>
    std::string udsPath = uds_for(vm, data_port);

    // Build argv
    std::vector<char *> argv;
    std::string exe = "./cuda_server";
    std::string argUds = "--uds=" + udsPath;
    argv.push_back(exe.data());
    argv.push_back((char *)argUds.c_str());
    argv.push_back(nullptr);

    // Build env
    std::vector<std::string> envKVs;
    envKVs.emplace_back("CUDA_VISIBLE_DEVICES=" + mig_uuid); // pin to MIG slice. :contentReference[oaicite:9]{index=9}
    envKVs.emplace_back("LD_LIBRARY_PATH=/usr/lib:/usr/local/lib"); // adjust as needed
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
        LOGE("posix_spawn for cuda_server failed: %s", strerror(rc));
        return {};
    }
    LOGI("spawned cuda_server pid=%d MIG=%s uds=%s", pid, mig_uuid.c_str(), udsPath.c_str());
    return {.pid = pid};
}

void reap_children() {
    int status = 0;
    pid_t p;
    while ((p = ::waitpid(-1, &status, WNOHANG)) > 0) {
        LOGI("reaped pid=%d status=%d", p, status);
    }
}

// Handle one control connection (guest side) for a VM.
void handle_vm_client(int cfd, VmState &vm, NvmlMig &mig) {
    // Protocol: newline-delimited JSON commands.
    // Example:
    //   {"op":"alloc","size_gb":10}
    //   {"op":"release"}
    //   {"op":"resize","size_gb":20}
    FILE *fp = fdopen(cfd, "r+");
    if (!fp) {
        ::close(cfd);
        return;
    }

    int conn_id = cfd; // use fd as connection id.
    char *line = nullptr;
    size_t cap = 0;
    bool alive = true;

    nvmlGpuInstance_t gi = {};
    nvmlComputeInstance_t ci = {};
    while (alive && getline(&line, &cap, fp) != -1) {
        try {
            json req = json::parse(line);
            std::string op = req.value("op", "");
            if (op == "alloc") {
                unsigned sizeGB = req.value("size_gb", 10u);
                // Allocate MIG (GPU 0 for now; extend to multi-GPU later)
                std::string mig_uuid = mig.allocateMig(/*gpu*/ 0, sizeGB, &gi, &ci);

                // Assign a data port
                uint32_t data_port;
                {
                    std::scoped_lock lk(vm.mu);
                    data_port = vm.next_data_port++;
                }

                // Spawn server pinned to MIG
                auto server = spawn_cuda_server(vm.cfg, data_port, mig_uuid);

                {
                    std::scoped_lock lk(vm.mu);
                    vm.assignments[conn_id] = Assignment{mig_uuid, data_port, server};
                    vm.mig_handles[conn_id] = {gi, ci};
                }

                // Reply
                json resp = {{"status", "ok"}, {"mig_uuid", mig_uuid}, {"data_port", data_port}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);
            } else if (op == "release") {
                std::scoped_lock lk(vm.mu);
                auto it = vm.assignments.find(conn_id);
                if (it != vm.assignments.end()) {
                    // Kill server
                    if (it->second.server.pid > 0)
                        kill(it->second.server.pid, SIGTERM);
                    reap_children();
                    // Destroy MIG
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
                // Simplest approach: release then alloc with new size
                unsigned sizeGB = req.value("size_gb", 20u);
                {
                    std::scoped_lock lk(vm.mu);
                    auto it = vm.assignments.find(conn_id);
                    if (it != vm.assignments.end()) {
                        if (it->second.server.pid > 0)
                            kill(it->second.server.pid, SIGTERM);
                    }
                }
                reap_children();
                // Destroy old MIG
                {
                    std::scoped_lock lk(vm.mu);
                    auto mh = vm.mig_handles[conn_id];
                    mig.destroyMig(mh.first, mh.second);
                    vm.assignments.erase(conn_id);
                    vm.mig_handles.erase(conn_id);
                }
                // Allocate new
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
            } else {
                json resp = {{"status", "error"}, {"error", "unknown op"}};
                std::string s = resp.dump() + "\n";
                fwrite(s.data(), 1, s.size(), fp);
                fflush(fp);
            }
        } catch (const std::exception &e) {
            LOGE("client parse/handle error: %s", e.what());
            break;
        }
    }

    // Connection lost: cleanup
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
            } catch (...) { /* log if desired */
            }
            vm.mig_handles.erase(it2);
        }
        vm.assignments.erase(conn_id);
    }

    if (line)
        free(line);
    fclose(fp);
}

void control_listener_thread(VmState &vm, NvmlMig &mig) {
    vm.next_data_port = vm.cfg.data_port_base;

    // Ensure the control UDS exists and is owned by us
    const std::string ctl_path = uds_for(vm.cfg, vm.cfg.control_port);
    int sfd = make_unix_server(ctl_path);
    if (sfd < 0) {
        LOGE("failed to bind control socket %s", ctl_path.c_str());
        return;
    }
    LOGI("VM %s control listening on %s", vm.cfg.vm_id.c_str(), ctl_path.c_str());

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

int main(int argc, char **argv) {
    signal(SIGCHLD, SIG_IGN); // or use reap_children in a loop

    try {
        NvmlMig mig;
        // Enable MIG at startup (Hopper: immediate, non-persistent across reboot)
        // :contentReference[oaicite:10]{index=10}
        // mig.enableMigOnGpu(/*gpu_index*/ 0);

        // Start one listener per VM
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
