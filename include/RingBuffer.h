#pragma once

#include <vector>
#include <atomic>
#include <cstddef>
#include <algorithm>

namespace VoxPath {

/**
 * @brief A lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
 * 
 * This class is designed for low-latency audio processing. It uses atomic
 * indices with acquire/release memory ordering to ensure thread safety
 * without mutexes.
 */
template <typename T>
class RingBuffer {
public:
    /**
     * @brief Construct a new Ring Buffer object
     * 
     * @param size The size of the buffer. Will be effectively rounded down if not utilized fully, 
     *             but for simplicity we just allocate 'size'. 
     *             Note: For bit-mask optimization, power-of-two is preferred, 
     *             but we will use modulo for general correctness first.
     */
    explicit RingBuffer(size_t size) 
        : buffer_(size), readIndex_(0), writeIndex_(0) {}

    /**
     * @brief Writes data into the buffer. Thread-safe for the Producer.
     * 
     * @param input Pointer to the data to write.
     * @param frames Number of frames (elements) to write.
     * @return size_t Number of frames actually written.
     */
    size_t write(const T* input, size_t frames) {
        if (frames == 0) return 0;

        const size_t currentWrite = writeIndex_.load(std::memory_order_relaxed);
        const size_t currentRead = readIndex_.load(std::memory_order_acquire);
        
        const size_t capacity = buffer_.size();
        // Calculate available space
        // If write >= read, space is (capacity - write) + read - 1? 
        // A simpler way: free = capacity - (write - read)
        // Note: we leave one slot empty to distinguish full vs empty if using indices directly,
        // unless we use a size count or allow full wrap.
        // Let's use the convention: size = write - read.
        // free = capacity - size
        
        size_t size = currentWrite - currentRead;
        size_t freeSpace = capacity - size;

        if (freeSpace == 0) return 0;

        size_t toWrite = std::min(frames, freeSpace);

        size_t writePos = currentWrite % capacity;
        size_t firstChunk = std::min(toWrite, capacity - writePos);

        std::copy_n(input, firstChunk, buffer_.begin() + writePos);
        
        if (firstChunk < toWrite) {
            std::copy_n(input + firstChunk, toWrite - firstChunk, buffer_.begin());
        }

        // Release the data to the consumer
        writeIndex_.store(currentWrite + toWrite, std::memory_order_release);

        return toWrite;
    }

    /**
     * @brief Reads data from the buffer. Thread-safe for the Consumer.
     * 
     * @param output Pointer to the buffer to copy data into.
     * @param frames Number of frames to read.
     * @return size_t Number of frames actually read.
     */
    size_t read(T* output, size_t frames) {
        if (frames == 0) return 0;

        const size_t currentRead = readIndex_.load(std::memory_order_relaxed);
        const size_t currentWrite = writeIndex_.load(std::memory_order_acquire);
        
        size_t available = currentWrite - currentRead;
        if (available == 0) return 0;

        size_t toRead = std::min(frames, available);
        
        size_t capacity = buffer_.size();
        size_t readPos = currentRead % capacity;
        size_t firstChunk = std::min(toRead, capacity - readPos);

        std::copy_n(buffer_.begin() + readPos, firstChunk, output);

        if (firstChunk < toRead) {
            std::copy_n(buffer_.begin(), toRead - firstChunk, output + firstChunk);
        }

        // Release the free space back to the producer
        readIndex_.store(currentRead + toRead, std::memory_order_release);

        return toRead;
    }

    /**
     * @brief Get number of items available to read.
     */
    size_t getReadAvailable() const {
        // write - read
        return writeIndex_.load(std::memory_order_acquire) - readIndex_.load(std::memory_order_relaxed);
    }

    /**
     * @brief Get number of items available to write.
     */
    size_t getWriteAvailable() const {
        return buffer_.size() - getReadAvailable();
    }

private:
    std::vector<T> buffer_;
    
    // Align atomic indices to cache lines to prevent false sharing
    // std::hardware_destructive_interference_size is C++17 but optional support in some compilers.
    // We will use alignas(64) as a safe default for x64/ARM.
    alignas(64) std::atomic<size_t> readIndex_;
    alignas(64) std::atomic<size_t> writeIndex_;
};

} // namespace VoxPath
