#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <unistd.h>

extern "C" {
void* yunhai_orb_open(const char*, const char*);
void yunhai_orb_reset(void*);
int yunhai_orb_track(void*, const uint8_t*, int, int, double, float*, uint64_t*, int*);
int yunhai_orb_landmarks(void*, float*, uint8_t*, int, float*, double*);
void yunhai_orb_shutdown(void*);
}

namespace {
constexpr int width = 640;
constexpr int height = 360;
constexpr int capacity = 12000;

template <typename T>
bool receive(T* value, size_t count = 1) {
    return std::fread(value, sizeof(T), count, stdin) == count;
}

template <typename T>
void send(FILE* wire, const T* value, size_t count = 1) {
    std::fwrite(value, sizeof(T), count, wire);
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    // The native library logs to stdout. Reserve the original stdout for binary replies.
    const int channel = dup(STDOUT_FILENO);
    if (channel < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    FILE* wire = fdopen(channel, "wb");
    if (!wire) return 1;
    void* tracker = yunhai_orb_open(argv[1], argv[2]);
    if (!tracker) return 1;
    std::fputc('Y', wire);
    std::fflush(wire);

    std::vector<uint8_t> image(width * height);
    std::vector<float> points(capacity * 3);
    std::vector<uint8_t> descriptors(capacity * 32);
    std::array<float, 16> pose{};
    for (int command; (command = std::fgetc(stdin)) != EOF && command != 'X';) {
        if (command == 'T') {
            double stamp = 0;
            uint64_t map = 0;
            int inliers = 0;
            if (!receive(&stamp) || !receive(image.data(), image.size())) break;
            const int state = yunhai_orb_track(tracker, image.data(), width, height, stamp, pose.data(), &map, &inliers);
            send(wire, &state);
            send(wire, &map);
            send(wire, &inliers);
            send(wire, pose.data(), pose.size());
        } else if (command == 'M') {
            double stamp = 0;
            const int count = yunhai_orb_landmarks(tracker, points.data(), descriptors.data(), capacity, pose.data(), &stamp);
            send(wire, &count);
            send(wire, &stamp);
            send(wire, pose.data(), pose.size());
            send(wire, points.data(), count * 3);
            send(wire, descriptors.data(), count * 32);
        } else if (command == 'R') {
            yunhai_orb_reset(tracker);
            std::fputc('Y', wire);
        } else {
            break;
        }
        if (std::fflush(wire) == EOF) break;
    }
    yunhai_orb_shutdown(tracker);
    std::fclose(wire);
}
