#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sstream>
#include <string>
#include <system_error>

inline void pinProducer(int cpu)
{
    if (cpu < 0) return;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(cpu, &cpus);
    if (sched_setaffinity(0, sizeof(cpus), &cpus) != 0)
    {
        throw std::system_error(errno, std::generic_category(), "producer sched_setaffinity");
    }
}

inline std::string allowedCpus()
{
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0)
    {
        throw std::system_error(errno, std::generic_category(), "sched_getaffinity");
    }
    std::ostringstream result;
    const char* separator = "";
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    {
        if (!CPU_ISSET(cpu, &cpus)) continue;
        result << separator << cpu;
        separator = ",";
    }
    return result.str();
}

inline void recordThreadMasks(const std::filesystem::path& path)
{
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot record thread affinity");
    for (const auto& task : std::filesystem::directory_iterator("/proc/self/task"))
    {
        std::ifstream status(task.path() / "status");
        std::string name;
        std::string mask;
        for (std::string line; std::getline(status, line);)
        {
            if (line.rfind("Name:", 0) == 0) name = line.substr(6);
            if (line.rfind("Cpus_allowed_list:", 0) == 0) mask = line.substr(19);
        }
        if (!mask.empty()) output << task.path().filename().string() << '\t' << name << '\t' << mask << '\n';
    }
}
