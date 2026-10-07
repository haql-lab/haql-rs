#ifndef HAQL_CLI_DOCTOR_H
#define HAQL_CLI_DOCTOR_H

#include <string>

namespace haql {

// True when ANSI color should be suppressed (NO_COLOR env, TERM=dumb,
// or an explicit --no-color flag).
bool cli_no_color(bool explicit_no_color);

int cmd_doctor();
int cmd_demo();
int cmd_completions(const std::string& shell);
int cmd_version(bool json);

}  // namespace haql

#endif  // HAQL_CLI_DOCTOR_H
