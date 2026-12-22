#pragma once
#include "miranda/desk.hpp"
#include "miranda/files.hpp"
#include "miranda/python.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

namespace miranda {
struct PublicEvent {
    Id id;
    Time at;
    std::string kind, text;
    Id caption = 0;
};
struct Pixels {
    Id id;
    Time at;
    std::string rgb;
    int brightness;
};
struct ViewState {
    std::vector<PublicEvent> events;
    std::shared_ptr<const Pixels> frame;
    std::string error;
    DeskState desk;
    std::vector<std::pair<Id, std::string>> active_tasks;
};

// One owner of the database and decision loop. Capture and presentation can
// run at different rates; the camera mailbox keeps only its newest sample.
class ThinkingService {
  public:
    static constexpr int width = 320, height = 180;
    ThinkingService(const std::string& database, std::string source, int model_port = 0,
                    std::string model_alias = "robot", std::optional<bool> internet = std::nullopt, int sleep_batch = 6,
                    PythonTool::Runner python_runner = {}, std::vector<std::string> python_packages = {}, bool avatar = false, FileReader file_reader = {});
    ~ThinkingService();
    void submit_frame(std::string rgb);
    void submit_transcript(std::string text);
    void listening(bool active);
    void device_status(const std::string& text);
    void playback_result(Id caption, std::string status);
    ViewState poll(Id after_event, Id after_frame) const;
    void stop();

  private:
    Store store_;
    const std::string source_;
    const int model_port_;
    const std::string model_alias_;
    const bool internet_;
    const int sleep_batch_;
    const PythonTool python_;
    const FileReader files_;
    std::atomic<Id> generation_{0}, background_generation_{0};
    bool listening_ = false;
    std::deque<std::string> transcripts_;
    std::deque<std::pair<Id, std::string>> playback_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    Id frame_sequence_ = 0, event_sequence_ = 0;
    std::shared_ptr<const Pixels> incoming_, seen_;
    std::deque<PublicEvent> history_;
    DeskState desk_;
    std::vector<std::pair<Id, std::string>> active_tasks_;
    std::string error_;
    std::jthread worker_;

    void run();
    void publish(Time at, std::string kind, std::string text, Id caption = 0);
};
} // namespace miranda
