#include "Shared.hpp"
#include <cstdlib>

bool Aquamarine::envEnabled(const char* env) {
    const auto* e = getenv(env);
    return e && e[0] == '1' && e[1] == '\0';
}

bool Aquamarine::envExplicitlyDisabled(const char* env) {
    const auto* e = getenv(env);
    return e && e[0] == '0' && e[1] == '\0';
}

static bool trace = []() -> bool { return Aquamarine::envEnabled("AQ_TRACE"); }();

bool        Aquamarine::isTrace() {
    return trace;
}
