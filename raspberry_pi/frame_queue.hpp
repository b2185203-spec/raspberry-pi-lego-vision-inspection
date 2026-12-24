#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

enum class FullQueuePolicy { drop_oldest, wait };

template <class T>
class FrameQueue
{
public:
    explicit FrameQueue(std::size_t capacity) : capacity_(capacity)
    {
        if (capacity < 1 || capacity > 2)
        {
            throw std::invalid_argument("Frame queue capacity must be 1 or 2");
        }
    }

    bool push(T frame, FullQueuePolicy policy = FullQueuePolicy::drop_oldest)
    {
        std::unique_lock lock(mutex_);
        if (policy == FullQueuePolicy::wait)
        {
            space_.wait(lock, [&] { return closed_ || frames_.size() < capacity_; });
        }
        if (closed_)
        {
            return false;
        }
        if (frames_.size() == capacity_)
        {
            frames_.pop_front();
            ++dropped_;
        }
        frames_.push_back(std::move(frame));
        ready_.notify_one();
        return true;
    }

    std::optional<T> pop()
    {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return closed_ || !frames_.empty(); });
        if (frames_.empty())
        {
            return std::nullopt;
        }
        T frame = std::move(frames_.front());
        frames_.pop_front();
        space_.notify_one();
        return frame;
    }

    void close()
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
        ready_.notify_all();
        space_.notify_all();
    }

    std::size_t dropped() const
    {
        std::lock_guard lock(mutex_);
        return dropped_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable space_;
    std::deque<T> frames_;
    std::size_t dropped_ = 0;
    bool closed_ = false;
};
