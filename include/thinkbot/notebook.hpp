#pragma once
#include "thinkbot/web.hpp"
#include "thinkbot/python.hpp"
#include <future>
#include <stop_token>

namespace thinkbot {
// The executive owns SQLite. Each disposable worker does I/O, inference or an
// isolated experiment on a copied snapshot and returns its result for validation.
class Notebook {
    Store& store_;
    const PythonTool& python_;
    std::stop_source cancel_python_;
    Time next_python_ = 0;
    const int port_, batch_size_;
    const std::string alias_;
    const bool internet_;
    std::atomic<Id>& generation_;
    Id expected_ = 0;
    ResearchProgress progress_;
    Time next_work_, next_fetch_ = 0;
    int failures_ = 0;
    std::string phase_;
    Json inputs_;
    std::future<Json> job_;

  public:
    Notebook(Store&, int port, std::string alias, bool internet, int batch_size, std::atomic<Id>& generation,
             Time start, const PythonTool& python, ResearchProgress progress);
    ~Notebook();
    using Update = std::pair<std::string, std::string>;
    std::vector<Update> tick(Time now, bool available);
};
} // namespace thinkbot
