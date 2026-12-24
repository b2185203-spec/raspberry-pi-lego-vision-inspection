#pragma once

#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <system_error>

namespace shutdown_signal
{
inline volatile std::sig_atomic_t requested = 0;

inline void handle(int)
{
    requested = 1;
}

inline void setMask(int operation)
{
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    const int result = pthread_sigmask(operation, &signals, nullptr);
    if (result != 0)
    {
        throw std::system_error(result, std::generic_category(), "pthread_sigmask");
    }
}

// Block before starting workers so the main thread can be the sole signal recipient.
inline void install()
{
    setMask(SIG_BLOCK);
    struct sigaction action{};
    action.sa_handler = handle;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) != 0 || sigaction(SIGTERM, &action, nullptr) != 0)
    {
        throw std::system_error(errno, std::generic_category(), "sigaction");
    }
}
} // namespace shutdown_signal
