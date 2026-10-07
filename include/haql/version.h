#ifndef HAQL_VERSION_H
#define HAQL_VERSION_H

// Single source of truth for the product version.
// Bump here only — every UI surface (banner, status, REPL, --json) reads this.
#define HAQL_VERSION_MAJOR 0
#define HAQL_VERSION_MINOR 2
#define HAQL_VERSION_PATCH 0
#define HAQL_VERSION_STRING "0.2.0"

namespace haql {
inline const char* version_string() { return HAQL_VERSION_STRING; }
}  // namespace haql

#endif  // HAQL_VERSION_H
