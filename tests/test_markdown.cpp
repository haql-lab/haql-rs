#include "haql/cli/markdown.h"

#include <iostream>
#include <string>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  } else {
    std::cout << "ok: " << msg << "\n";
  }
}

int main() {
  // ── row / separator detection ─────────────────────────────────────
  check(md_is_table_row("| a | b |"), "pipe line is a table row");
  check(md_is_table_row("  | a | b |"), "indented pipe line is a row");
  check(!md_is_table_row("plain prose"), "prose is not a row");
  check(!md_is_table_row("| single"), "one pipe is not a row");
  check(md_is_table_sep("| --- | :---: | ---: |"), "sep row detected");
  check(md_is_table_sep("|---|---|"), "compact sep detected");
  check(!md_is_table_sep("| a | b |"), "data row is not a sep");

  // ── the gamma-ray wireline table from the field report ────────────
  const std::vector<std::string> block = {
      "| **Gamma-ray (GR)** | Natural radioactivity | Lithology (sand vs "
      "shale), shale volume |",
      "| **Density (DEN)** | Bulk density | Porosity, rock type |",
      "|---|---|---|",
      "| **Neutron porosity (NPHI)** | Hydrogen content | Porosity, fluid "
      "type |",
      "| **Resistivity (RES)** | Electrical resistance | Fluid conductivity, "
      "salinity, water saturation |",
  };
  const std::vector<std::string> table = md_format_table(block);
  check(!table.empty(), "wireline block formats as a table");
  if (!table.empty()) {
    // 2 header rows, rule, then body rows
    check(table.size() == 5, "headers + rule + 2 body rows");
    check(table[0].find("Gamma-ray (GR)") != std::string::npos,
          "header text kept");
    check(table[0].find("**") == std::string::npos,
          "bold markers stripped from cells");
    check(table[2].find_first_not_of("-+") == std::string::npos,
          "third line is a dash rule");
    // every data row has the same visible width (aligned columns)
    bool aligned = true;
    std::size_t w = 0;
    for (std::size_t i = 0; i < table.size(); ++i) {
      if (i == 2) {
        continue;
      }
      const std::size_t vw = md_visible_len(table[i]);
      if (i == 0) {
        w = vw;
      } else if (vw != w) {
        aligned = false;
      }
    }
    check(aligned, "all rows share one width");
    check(table[1].size() == w, "rule spans the table width");
    // no raw markdown separator (| --- |) leaks into the output: such a
    // line holds only pipes, dashes, colons and spaces.
    bool leak = false;
    for (const std::string& l : table) {
      if (l.find('|') == std::string::npos) {
        continue;
      }
      bool only_sep = true;
      for (char ch : l) {
        if (ch != '|' && ch != '-' && ch != ':' && ch != ' ') {
          only_sep = false;
          break;
        }
      }
      if (only_sep) {
        leak = true;
      }
    }
    check(!leak, "no raw --- separator in output");
  }

  // ── width-capped tables fit the terminal ──────────────────────────
  {
    // The same wireline block capped at 60 columns: every emitted line
    // must fit, stay aligned, and keep all cell text.
    const std::vector<std::string> wide_block = {
        "| **Gamma-ray (GR)** | Natural radioactivity | Lithology (sand vs "
        "shale), shale volume |",
        "|---|---|---|",
        "| **Density (DEN)** | Bulk density | Porosity, rock type |",
        "| **Resistivity (RES)** | Electrical resistance | Fluid "
        "conductivity, salinity, water saturation |",
    };
    const std::vector<std::string> wide_table = md_format_table(wide_block, 60);
    check(!wide_table.empty(), "capped table still formats");
    bool fits = true;
    for (const std::string& wl : wide_table) {
      if (md_visible_len(wl) > 60) {
        fits = false;
      }
    }
    check(fits, "every capped line fits in 60 columns");
    bool aligned = true;
    // all data lines share the rule width
    std::size_t rule_w = 0;
    for (const std::string& wl : wide_table) {
      if (wl.find_first_not_of("-+") == std::string::npos) {
        rule_w = md_visible_len(wl);
      }
    }
    for (const std::string& wl : wide_table) {
      if (wl.find_first_not_of("-+") == std::string::npos) {
        continue;
      }
      if (md_visible_len(wl) != rule_w) {
        aligned = false;
      }
    }
    check(aligned, "capped rows align to the rule width");
    check(rule_w <= 60, "rule fits in 60 columns");
    std::string flat;
    for (const std::string& wl : wide_table) {
      flat += wl + " ";
    }
    check(flat.find("Gamma-ray") != std::string::npos &&
              flat.find("(GR)") != std::string::npos,
          "capped table keeps header text");
    check(flat.find("water saturation") != std::string::npos,
          "capped table keeps wrapped cell text");
  }
  // ── cell wrapping ─────────────────────────────────────────────────
  {
    const std::vector<std::string> w = md_wrap_cell("aa bb cc dd", 5);
    check(w.size() == 2 && w[0] == "aa bb" && w[1] == "cc dd",
          "cell wraps on spaces");
    check(md_wrap_cell("", 5).size() == 1, "empty cell wraps to one line");
    check(md_wrap_cell("abcdefghij", 4).size() == 3,
          "overlong word hard-splits");
  }
  {
    // No separator but consistent columns: first row becomes the header
    // (models often omit the separator row).
    const std::vector<std::string> no_sep = {"| a | b |", "| c | d |"};
    const std::vector<std::string> t = md_format_table(no_sep);
    check(t.size() == 3, "separator-less run formats header+rule+row");
    if (t.size() == 3) {
      check(t[0].find("a") != std::string::npos, "first row is the header");
      check(t[1].find_first_not_of("-+") == std::string::npos,
            "rule synthesized without separator");
    }
    check(md_format_table({}).empty(), "empty block is not a table");
    check(md_format_table({"| --- |", "| a |"}).empty(),
          "leading separator is not a table");
    check(md_format_table({"| a | b |", "| c |"}).empty(),
          "ragged run without separator is not a table");
    check(md_format_table({"| a |", "| b |"}).empty(),
          "single-column run without separator is not a table");
  }

  // ── trailing empty cells keep their column ──────────────────────
  {
    // The gas-table shape: rows end "| <spaces> |" with an empty second
    // column. That empty column must survive, or column counts disagree
    // and the whole table is dropped.
    const std::vector<std::string> gas_block = {
        "| What it controls | Why it matters |",
        "| Pressure-drive pushes oil to wells. |  |",
        "| Mobility shapes the sweep pattern. |  |",
    };
    const std::vector<std::string> gas_table = md_format_table(gas_block, 76);
    check(gas_table.size() == 4, "trailing-empty table formats (hdr+rule+2)");
    if (gas_table.size() == 4) {
      check(gas_table[0].find("Why it matters") != std::string::npos,
            "second column header kept");
      bool fits = true;
      for (const std::string& wl : gas_table) {
        if (md_visible_len(wl) > 76) {
          fits = false;
        }
      }
      check(fits, "trailing-empty table fits in 76 columns");
    }
  }

  // ── prose helpers ─────────────────────────────────────────────────
  {
    const std::vector<std::string> lines =
        md_split_lines("one\ntwo\nthree");
    check(lines.size() == 3 && lines[1] == "two", "split_lines works");
    check(md_strip_inline("**Why** it matters") == "Why it matters",
          "bold stripped");
  }

  if (failures == 0) {
    std::cout << "All markdown tests passed.\n";
  } else {
    std::cerr << failures << " markdown test(s) FAILED.\n";
  }
  return failures;
}
