#include "miranda/robot.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr auto usage =
    "miranda replay FIXTURE [--db PATH] [--until SECONDS]\n"
    "miranda inspect DB\n"
    "miranda tasks DB\n";
miranda::Time offset(std::string_view s) {
    miranda::Time t;
    auto [end, ec] = std::from_chars(s.data(), s.data()+s.size(), t);
    if (ec != std::errc{} || end != s.data()+s.size() || t < 0 || t > 7*86400)
        throw std::runtime_error("invalid --until offset");
    return t;
}
}
int main(int argc, char** argv) {
    using namespace miranda;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage;
            return 0;
        }
        if (argc < 3) throw std::runtime_error(usage);
        std::string command(argv[1]);
        if (command == "inspect" && argc == 3) {
            std::cout << Store(argv[2], true).inspect().dump(2) << '\n';
        } else if (command == "tasks" && argc == 3) {
            std::cout << Store(argv[2], true).tasks().dump(2) << '\n';
        } else if (command == "replay") {
            auto fixture = Fixture::load(argv[2]);
            std::string path;
            Time until = fixture.end;
            for (int i = 3; i < argc; i += 2) {
                if (i+1 >= argc) throw std::runtime_error(usage);
                std::string_view option(argv[i]);
                if (option == "--db") path = argv[i+1];
                else if (option == "--until") until = fixture.start + offset(argv[i+1]);
                else throw std::runtime_error(usage);
            }
            Store store(path);
            ScriptedModel model(fixture.script);
            replay(store, fixture, model, until);
            std::cout << store.inspect().dump(2) << '\n';
        } else throw std::runtime_error(usage);
    } catch (const std::exception& e) {
        std::cerr << "miranda: " << e.what() << '\n';
        return 1;
    }
}
