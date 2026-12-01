#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>

#include "System.h"
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"

namespace {
struct Tracker {
    ORB_SLAM3::System system;
    ORB_SLAM3::Map* map = nullptr;
    Tracker(const char* vocabulary, const char* settings)
        : system(vocabulary, settings, ORB_SLAM3::System::MONOCULAR, false) {}
};

void copy_pose(const Sophus::SE3f& pose, float* output) {
    const Eigen::Matrix4f matrix = pose.matrix();
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            output[row * 4 + column] = matrix(row, column);
}
}

extern "C" {

void* yunhai_orb_open(const char* vocabulary, const char* settings) {
    try {
        return new Tracker(vocabulary, settings);
    } catch (const std::exception& error) {
        std::cerr << "Yunhai ORB init: " << error.what() << std::endl;
        return nullptr;
    }
}

void yunhai_orb_reset(void* handle) {
    auto& tracker = *static_cast<Tracker*>(handle);
    tracker.map = nullptr;
    tracker.system.Reset();
}

int yunhai_orb_track(void* handle, const uint8_t* pixels, int width, int height,
                     double timestamp, float* c2w, uint64_t* map_id, int* inliers) {
    auto& tracker = *static_cast<Tracker*>(handle);
    try {
        cv::Mat image(height, width, CV_8UC1, const_cast<uint8_t*>(pixels));
        const Sophus::SE3f w2c = tracker.system.TrackMonocular(image, timestamp);
        const int state = tracker.system.GetTrackingState();
        *inliers = 0;
        if (state != ORB_SLAM3::Tracking::OK) return state;
        tracker.map = nullptr;
        for (auto* point : tracker.system.GetTrackedMapPoints()) {
            if (!point || point->isBad()) continue;
            ++*inliers;
            if (!tracker.map) tracker.map = point->GetMap();
        }
        if (tracker.map) *map_id = tracker.map->GetId();
        copy_pose(w2c.inverse(), c2w);
        return state;
    } catch (const std::exception& error) {
        std::cerr << "Yunhai ORB track: " << error.what() << std::endl;
        return -2;
    }
}

int yunhai_orb_landmarks(void* handle, float* points, uint8_t* descriptors, int capacity,
                        float* first_c2w, double* first_time) {
    auto& tracker = *static_cast<Tracker*>(handle);
    if (!tracker.map) return 0;
    std::unique_lock<std::mutex> lock(tracker.map->mMutexMapUpdate);
    ORB_SLAM3::KeyFrame* earliest = nullptr;
    for (auto* keyframe : tracker.map->GetAllKeyFrames()) {
        if (!keyframe->isBad() && (!earliest || keyframe->mTimeStamp < earliest->mTimeStamp))
            earliest = keyframe;
    }
    if (!earliest) return 0;
    copy_pose(earliest->GetPoseInverse(), first_c2w);
    *first_time = earliest->mTimeStamp;
    auto map_points = tracker.map->GetAllMapPoints();
    const size_t step = std::max<size_t>(1, (map_points.size() + capacity - 1) / capacity);
    int count = 0;
    for (size_t index = 0; index < map_points.size() && count < capacity; index += step) {
        auto* point = map_points[index];
        if (point->isBad()) continue;
        const cv::Mat descriptor = point->GetDescriptor();
        if (descriptor.empty() || descriptor.total() != 32) continue;
        const Eigen::Vector3f position = point->GetWorldPos();
        if (!position.allFinite()) continue;
        std::memcpy(points + count * 3, position.data(), 3 * sizeof(float));
        std::memcpy(descriptors + count * 32, descriptor.ptr<uint8_t>(), 32);
        ++count;
    }
    return count;
}

void yunhai_orb_shutdown(void* handle) {
    // ORB-SLAM3 owns process-lifetime threads; Shutdown signals their stop.
    if (handle) static_cast<Tracker*>(handle)->system.Shutdown();
}

}
