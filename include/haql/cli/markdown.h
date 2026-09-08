#ifndef HAQL_CLI_MARKDOWN_H
#define HAQL_CLI_MARKDOWN_H

// Minimal markdown table rendering for the chat TUI transcript.
//
// AI replies arrive as raw markdown; a pipe table printed verbatim wraps
// into unreadable confetti ("| a | b |" split across lines). These pure
// helpers detect pipe-table blocks and re-emit them as aligned plain-text
// tables. Output is ASCII only (plus any codes already inside cells), so
// NO_COLOR output stays clean. Everything else passes through untouched
// for the normal word-wrap path.

#include <string>
#include <vector>

namespace haql {

inline std::string md_trim(const std::string& s) {
  const std::string::size_type first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::string::size_type last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

// Visible width: UTF-8 continuation bytes and ANSI CSI sequences don't count.
inline std::size_t md_visible_len(const std::string& s) {
  std::size_t width = 0;
  std::string::size_type i = 0;
  while (i < s.size()) {
    const unsigned char ch = static_cast<unsigned char>(s[i]);
    if (ch == 0x1BU && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size()) {
        const unsigned char mid = static_cast<unsigned char>(s[i]);
        ++i;
        if (mid >= 0x40U && mid <= 0x7EU) {
          break;
        }
      }
      continue;
    }
    if ((ch & 0xC0U) != 0x80U) {
      ++width;
    }
    ++i;
  }
  return width;
}

inline std::vector<std::string> md_split_lines(const std::string& text) {
  std::vector<std::string> out;
  std::string::size_type scan = 0;
  while (true) {
    const std::string::size_type nl = text.find('\n', scan);
    if (nl == std::string::npos) {
      out.push_back(text.substr(scan));
      break;
    }
    out.push_back(text.substr(scan, nl - scan));
    scan = nl + 1;
  }
  return out;
}

// Drop ** bold markers (presentation only; keeps tables readable).
inline std::string md_strip_inline(std::string s) {
  std::string::size_type at = 0;
  while ((at = s.find("**", at)) != std::string::npos) {
    s.erase(at, 2);
  }
  return s;
}

// A table row line: starts with '|' (after trim) and holds 2+ pipes.
inline bool md_is_table_row(const std::string& line) {
  const std::string t = md_trim(line);
  if (t.size() < 3 || t[0] != '|') {
    return false;
  }
  return t.find('|', 1) != std::string::npos;
}

// Split "| a | b |" into trimmed cells. Only the single leading empty
// from a leading pipe is dropped. A trailing empty is always a real cell:
// the end-of-line guard below means post-pipe content is pushed only when
// non-empty, so "| a |  |" keeps its empty second column.
inline std::vector<std::string> md_split_row(const std::string& line) {
  std::vector<std::string> cells;
  std::string cur;
  for (std::string::size_type i = 0; i < line.size(); ++i) {
    if (line[i] == '|') {
      cells.push_back(md_trim(cur));
      cur.clear();
    } else {
      cur += line[i];
    }
  }
  if (!md_trim(cur).empty()) {
    cells.push_back(md_trim(cur));
  }
  if (!cells.empty() && cells.front().empty()) {
    cells.erase(cells.begin());
  }
  return cells;
}

inline bool md_is_sep_cell(const std::string& cell) {
  if (cell.empty()) {
    return false;
  }
  std::string::size_type i = 0;
  if (cell[i] == ':') {
    ++i;
  }
  std::size_t dashes = 0;
  while (i < cell.size() && cell[i] == '-') {
    ++i;
    ++dashes;
  }
  if (dashes == 0) {
    return false;
  }
  if (i < cell.size() && cell[i] == ':') {
    ++i;
  }
  return i == cell.size();
}

inline bool md_is_table_sep(const std::string& line) {
  if (!md_is_table_row(line)) {
    return false;
  }
  const std::vector<std::string> cells = md_split_row(line);
  if (cells.empty()) {
    return false;
  }
  for (const std::string& c : cells) {
    if (!md_is_sep_cell(c)) {
      return false;
    }
  }
  return true;
}

// Next atomic unit at `i`: a full CSI run, or one UTF-8 codepoint.
// Advances `i` past it and returns the slice.
inline std::string md_next_unit(const std::string& s,
                                std::string::size_type& i) {
  const unsigned char ch = static_cast<unsigned char>(s[i]);
  if (ch == 0x1BU && i + 1 < s.size() && s[i + 1] == '[') {
    std::string::size_type j = i + 2;
    while (j < s.size()) {
      const unsigned char mid = static_cast<unsigned char>(s[j]);
      ++j;
      if (mid >= 0x40U && mid <= 0x7EU) {
        break;
      }
    }
    const std::string unit = s.substr(i, j - i);
    i = j;
    return unit;
  }
  std::string::size_type j = i + 1;
  while (j < s.size() &&
         (static_cast<unsigned char>(s[j]) & 0xC0U) == 0x80U) {
    ++j;
  }
  const std::string unit = s.substr(i, j - i);
  i = j;
  return unit;
}

inline std::size_t md_unit_width(const std::string& unit) {
  if (unit.size() >= 2 && unit[0] == '\x1B' && unit[1] == '[') {
    return 0;
  }
  return 1;
}

// Greedy word-wrap of cell text to `width` visible columns. CSI runs pass
// through uncounted and are never split; overlong words hard-split on
// codepoint boundaries. Width 0 returns the text as one line.
inline std::vector<std::string> md_wrap_cell(const std::string& text,
                                             std::size_t width) {
  if (width == 0) {
    return {text};
  }
  std::vector<std::string> words;
  {
    std::string cur;
    std::string::size_type i = 0;
    while (i < text.size()) {
      if (text[i] == ' ') {
        if (!cur.empty()) {
          words.push_back(cur);
          cur.clear();
        }
        ++i;
      } else {
        cur += md_next_unit(text, i);
      }
    }
    if (!cur.empty()) {
      words.push_back(cur);
    }
  }
  std::vector<std::string> lines;
  std::string cur;
  std::size_t cur_w = 0;
  const auto push_word = [&](const std::string& w, std::size_t ww) {
    if (cur.empty()) {
      cur = w;
      cur_w = ww;
    } else if (cur_w + 1 + ww <= width) {
      cur += " " + w;
      cur_w += 1 + ww;
    } else {
      lines.push_back(cur);
      cur = w;
      cur_w = ww;
    }
  };
  for (const std::string& w : words) {
    const std::size_t ww = md_visible_len(w);
    if (ww <= width) {
      push_word(w, ww);
      continue;
    }
    // Overlong word: hard-split without breaking CSI runs or codepoints.
    if (!cur.empty()) {
      lines.push_back(cur);
      cur.clear();
      cur_w = 0;
    }
    std::string chunk;
    std::size_t chunk_w = 0;
    std::string::size_type i = 0;
    while (i < w.size()) {
      const std::string unit = md_next_unit(w, i);
      const std::size_t uw = md_unit_width(unit);
      if (chunk_w + uw > width && !chunk.empty()) {
        lines.push_back(chunk);
        chunk.clear();
        chunk_w = 0;
      }
      chunk += unit;
      chunk_w += uw;
    }
    cur = chunk;
    cur_w = chunk_w;
  }
  if (!cur.empty() || lines.empty()) {
    lines.push_back(cur);
  }
  return lines;
}

// Format a run of pipe-lines as aligned rows. With a separator row, rows
// before it are the header; without one, a run of 2+ rows with consistent
// multi-column counts still formats (first row = header), because models
// often omit the separator. Returns empty when the run is not a table.
inline std::vector<std::string> md_format_table(
    const std::vector<std::string>& block, std::size_t max_width = 0) {
  std::string::size_type sep = static_cast<std::string::size_type>(-1);
  for (std::string::size_type i = 0; i < block.size(); ++i) {
    if (md_is_table_sep(block[i])) {
      sep = i;
      break;
    }
  }
  const bool has_sep = (sep != static_cast<std::string::size_type>(-1));
  if (has_sep && sep == 0) {
    return {};
  }
  // Collect data rows (skip every separator row), clean cells.
  std::vector<std::vector<std::string>> head;
  std::vector<std::vector<std::string>> body;
  for (std::string::size_type i = 0; i < block.size(); ++i) {
    if (md_is_table_sep(block[i])) {
      continue;
    }
    std::vector<std::string> cells = md_split_row(block[i]);
    for (std::string& c : cells) {
      c = md_strip_inline(c);
    }
    if ((has_sep && i < sep) || (!has_sep && i == 0)) {
      head.push_back(cells);
    } else {
      body.push_back(cells);
    }
  }
  if (head.empty()) {
    return {};
  }
  if (!has_sep) {
    // No separator: only trust consistent multi-column runs.
    if (block.size() < 2 || head[0].size() < 2) {
      return {};
    }
    const std::size_t cols0 = head[0].size();
    for (const auto& r : body) {
      if (r.size() != cols0) {
        return {};
      }
    }
  }
  std::size_t cols = 0;
  for (const auto& r : head) {
    if (r.size() > cols) {
      cols = r.size();
    }
  }
  for (const auto& r : body) {
    if (r.size() > cols) {
      cols = r.size();
    }
  }
  if (cols == 0) {
    return {};
  }
  std::vector<std::size_t> widths(cols, 0);
  const auto account = [&](const std::vector<std::string>& r) {
    for (std::size_t c = 0; c < r.size(); ++c) {
      const std::size_t w = md_visible_len(r[c]);
      if (w > widths[c]) {
        widths[c] = w;
      }
    }
  };
  for (const auto& r : head) {
    account(r);
  }
  for (const auto& r : body) {
    account(r);
  }
  const auto emit = [&](const std::vector<std::string>& r) {
    std::string line;
    for (std::size_t c = 0; c < cols; ++c) {
      if (c > 0) {
        line += " | ";
      }
      const std::string cell = (c < r.size()) ? r[c] : "";
      line += cell;
      line += std::string(widths[c] - md_visible_len(cell), ' ');
    }
    return line;
  };
  const auto rule_line = [&](const std::vector<std::size_t>& w) {
    std::string rule;
    for (std::size_t c = 0; c < cols; ++c) {
      if (c > 0) {
        rule += "-+-";
      }
      rule += std::string(w[c], '-');
    }
    return rule;
  };
  std::size_t total_nat = 0;
  for (std::size_t c = 0; c < cols; ++c) {
    total_nat += widths[c];
  }
  total_nat += 3 * (cols > 0 ? cols - 1 : 0);
  std::vector<std::string> out;
  if (max_width == 0 || total_nat == 0 || total_nat <= max_width) {
    for (const auto& r : head) {
      out.push_back(emit(r));
    }
    out.push_back(rule_line(widths));
    for (const auto& r : body) {
      out.push_back(emit(r));
    }
    return out;
  }
  // Too wide: shrink columns proportionally (min 1) and wrap cell text.
  std::size_t avail = max_width - 3 * (cols - 1);
  if (avail < cols) {
    avail = cols;
  }
  std::vector<std::size_t> col_w(cols, 1);
  for (std::size_t c = 0; c < cols; ++c) {
    const std::size_t share = avail * widths[c] / total_nat;
    col_w[c] = (share < 1) ? 1 : share;
  }
  const auto emit_wrapped = [&](const std::vector<std::string>& r) {
    std::vector<std::vector<std::string>> cells;
    std::size_t height = 1;
    for (std::size_t c = 0; c < cols; ++c) {
      const std::string cell = (c < r.size()) ? r[c] : "";
      cells.push_back(md_wrap_cell(cell, col_w[c]));
      if (cells.back().size() > height) {
        height = cells.back().size();
      }
    }
    std::vector<std::string> rows;
    for (std::size_t h = 0; h < height; ++h) {
      std::string line;
      for (std::size_t c = 0; c < cols; ++c) {
        if (c > 0) {
          line += " | ";
        }
        const std::string part =
            (h < cells[c].size()) ? cells[c][h] : "";
        line += part;
        line += std::string(col_w[c] - md_visible_len(part), ' ');
      }
      rows.push_back(line);
    }
    return rows;
  };
  for (const auto& r : head) {
    const std::vector<std::string> rows = emit_wrapped(r);
    out.insert(out.end(), rows.begin(), rows.end());
  }
  out.push_back(rule_line(col_w));
  for (const auto& r : body) {
    const std::vector<std::string> rows = emit_wrapped(r);
    out.insert(out.end(), rows.begin(), rows.end());
  }
  return out;
}

}  // namespace haql

#endif
