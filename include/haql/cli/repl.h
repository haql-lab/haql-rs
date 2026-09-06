#ifndef HAQL_CLI_REPL_H
#define HAQL_CLI_REPL_H

namespace haql {

// Full-screen chat TUI (opencode/claude-code style), zero-dependency.
// - TTY: alternate screen, transcript + status bar + input box, ANSI only.
// - Non-TTY / Windows: plain readline fallback so pipes and CI keep working.
// Bare `haql-rs` and `haql-rs chat` both land here.
int cmd_repl();

}  // namespace haql

#endif
