#include "miranda/service.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace miranda;
PYBIND11_MODULE(_miranda, m) {
    py::class_<ThinkingService>(m, "ThinkingService", py::release_gil_before_calling_cpp_dtor())
        .def(py::init<const std::string&, std::string, int, std::string, std::optional<bool>, int, PythonTool::Runner, std::vector<std::string>, bool, FileReader>(), py::arg("database"), py::arg("source"),
             py::arg("model_port") = 0, py::arg("model_alias") = "robot", py::arg("internet") = py::none(), py::arg("sleep_batch") = 6,
             py::arg("python_runner") = nullptr, py::arg("python_packages") = std::vector<std::string>{}, py::arg("avatar") = false, py::arg("file_reader") = nullptr)
        .def("submit_transcript", &ThinkingService::submit_transcript)
        .def("listening", &ThinkingService::listening)
        .def("device_status", &ThinkingService::device_status)
        .def("playback_result", &ThinkingService::playback_result)
        .def("submit_frame", [](ThinkingService& service,
                                const py::bytes& data) { service.submit_frame(static_cast<std::string>(data)); })
        .def("stop", &ThinkingService::stop, py::call_guard<py::gil_scoped_release>())
        .def(
            "poll",
            [](const ThinkingService& service, Id after_event, Id after_frame) {
                auto state = service.poll(after_event, after_frame);
                py::dict result;
                py::list events, playback;
                for (auto& e : state.events)
                    events.append(py::make_tuple(e.id, e.at, e.kind, e.text));
                for (const auto& e : state.events)
                    if (e.kind == "speech")
                        playback.append(py::make_tuple(e.caption, e.at, e.text));
                result["playback"] = playback;
                result["events"] = events;
                result["error"] = state.error;
                result["posture"] = state.desk.posture;
                result["display"] = py::make_tuple(state.desk.kind, state.desk.title, state.desk.sections);
                result["active_tasks"] = state.active_tasks;
                result["frame"] = py::none();
                if (state.frame)
                    result["frame"] =
                        py::make_tuple(state.frame->id, state.frame->at, py::bytes(state.frame->rgb));
                return result;
            },
            py::arg("after_event") = 0, py::arg("after_frame") = 0);
}
