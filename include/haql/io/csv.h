#ifndef RESPIN_IO_CSV_H
#define RESPIN_IO_CSV_H

#include "haql/core/tensor.h"
#include <string>
#include <vector>

namespace haql {

/// Reads numeric CSV data into a 2-D tensor (no header, all numeric).
/// @param path     File path.
/// @param delim    Delimiter character (default ',').
/// @param skip_lines  Number of header lines to skip (default 0).
/// @return Tensor of shape [rows, cols].
Tensor read_csv(const std::string& path, char delim = ',', Index skip_lines = 0);

/// Writes a 2-D tensor to CSV.
void write_csv(const Tensor& data, const std::string& path, char delim = ',');

} // namespace haql

#endif
