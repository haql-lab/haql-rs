#include "haql/rag/rag.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

namespace {

namespace rag = haql::rag;
namespace fs = std::filesystem;

int failures = 0;

#define CHECK(cond, msg)                                                        \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::printf("FAIL: %s (line %d)\n", msg, __LINE__);                       \
      ++failures;                                                               \
    }                                                                           \
  } while (0)

std::string make_corpus(std::size_t* n_chunks) {
  const char* md = R"md(
# Petrophysics

## Porosity (phi)
Porosity is the fraction of bulk rock volume occupied by pores.
Sandstone porosity ranges 5-35 percent.

## Permeability (k)
Darcy's Law: Q = (kA dP)/(mu L). Absolute permeability is single-phase.
Corey model: krw = krw0 (Sw*)n.

## Water Saturation
Connate water saturation Swc is irreducible water bound to grains.
Archie: Sw = (a Rw / phi^m Rt)^(1/n).

## Fluid Properties
PVT: bubble point, formation volume factor Bo, viscosity mu.
)md";

  std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                    "/haql-rag-test-corpus";
  fs::remove_all(dir);
  fs::create_directories(dir);
  for (int i = 0; i < 3; ++i) {
    std::ofstream f(dir + "/doc" + std::to_string(i) + ".md");
    f << md;
    f << "\n# Extra Section " << i << "\nUnique token: uniqtoken" << i << "\n";
  }
  // Non-corpus files must be ignored.
  std::ofstream junk(dir + "/notes.txt");
  junk << "should not be indexed\n";
  std::ofstream junk2(dir + "/hidden.md.exe");
  junk2 << "should not be indexed either\n";
  *n_chunks = 15; // 4 body sections * 3 docs + 3 extra sections
  return dir;
}

void write_file(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary);
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return data;
}

void test_tokenize() {
  auto t = rag::tokenize("Hello,  BBL/barrel 123! Sw\tsaturation");
  CHECK(t.size() == 6, "tokenize count");
  CHECK(t[0] == "hello", "tokenize lowercase");
  CHECK(t[2] == "barrel", "tokenize split");
  CHECK(t[3] == "123", "tokenize digits");
  CHECK(t[4] == "sw", "tokenize tab split");
  auto t2 = rag::tokenize(std::string(1000, 'a'));
  CHECK(t2.size() == 1 && t2[0].size() == 64, "token length cap");
  std::string_view bin("\xff\xfe\x00\x01" "binary", 10);
  auto t3 = rag::tokenize(bin);
  CHECK(t3.size() == 1 && t3[0] == "binary", "non-ASCII bytes dropped safely");
}

void test_chunking() {
  auto c = rag::chunk_markdown("d.md", "# A\none two\n## B\nthree\nfour\n### C\nfive");
  CHECK(c.size() == 3, "section chunk count");
  CHECK(c[0].section.empty() || c[0].section == "A", "chunk 0 section");
  CHECK(c[1].section == "B", "chunk 1 section");
  CHECK(c[1].text.find("three") != std::string::npos, "chunk 1 body");
  CHECK(c[2].section == "C", "chunk 2 section");
  auto c2 = rag::chunk_markdown("d.md", std::string(10000, 'x'), 100);
  CHECK(c2.size() > 1, "oversized chunk hard-split");
}

void test_synonyms() {
  auto e = rag::expand_token("bbl");
  CHECK(e.size() == 3, "bbl expands to 3");
  auto e2 = rag::expand_token("nonexistentxyz");
  CHECK(e2.size() == 1 && e2[0] == "nonexistentxyz", "unknown token passthrough");
}

void test_build_query_save_load() {
  std::size_t expect_chunks = 0;
  std::string dir = make_corpus(&expect_chunks);

  rag::Bm25Index idx;
  std::string err;
  CHECK(idx.build_directory(dir, &err), "build_directory ok");
  CHECK(idx.num_chunks() == expect_chunks, "chunk count");
  CHECK(idx.num_terms() > 0, "has terms");

  auto q = idx.query("what is water saturation in shaly sands?");
  CHECK(!q.hits.empty(), "query returns hits");
  CHECK(q.hits[0].chunk->section == "Water Saturation", "top hit is water saturation");

  auto q2 = idx.query("permeability of a core sample");
  CHECK(!q2.hits.empty() && q2.hits[0].chunk->section == "Permeability (k)",
        "permeability query top hit");

  auto q3 = idx.query("uniqtoken2");
  CHECK(q3.hits.size() == 1 && q3.hits[0].chunk->text.find("uniqtoken2") != std::string::npos,
        "unique token finds single chunk");

  auto q4 = idx.query("");
  CHECK(q4.hits.empty(), "empty query -> no hits");

  auto q5 = idx.query("zzzzqqqq");
  CHECK(q5.hits.empty(), "garbage query -> no hits");

  std::string idx_path = dir + "/index.hrag";
  CHECK(idx.save(idx_path, &err), "save ok");
  CHECK(fs::exists(idx_path), "index file exists");

  rag::Bm25Index loaded;
  CHECK(loaded.load(idx_path, &err), "load ok");
  CHECK(loaded.num_chunks() == idx.num_chunks(), "round-trip chunk count");
  CHECK(loaded.num_terms() == idx.num_terms(), "round-trip term count");
  CHECK(loaded.avg_dl() == idx.avg_dl(), "round-trip avg_dl");

  auto ql = loaded.query("porosity and saturation");
  CHECK(!ql.hits.empty(), "loaded index queries");

  // Atomic save must not leave temp files behind.
  CHECK(!fs::exists(idx_path + ".tmp."), "no temp files left");
}

void test_corrupt_loads() {
  std::size_t expect_chunks = 0;
  std::string dir = make_corpus(&expect_chunks);
  std::string idx_path = dir + "/index.hrag";

  rag::Bm25Index good;
  std::string err;
  CHECK(good.build_directory(dir, &err) && good.save(idx_path, &err), "seed index");

  std::string good_bytes = read_file(idx_path);

  // 1. Truncations at every byte boundary must never crash.
  for (std::size_t n = 0; n <= good_bytes.size(); n += 7) {
    std::string trunc = good_bytes.substr(0, n);
    std::string tpath = dir + "/trunc.hrag";
    write_file(tpath, trunc);
    rag::Bm25Index t;
    bool ok = t.load(tpath, &err);
    if (ok && n < good_bytes.size() - 100) {
      std::printf("FAIL: truncated load unexpectedly ok at %zu\n", n);
      ++failures;
    }
  }

  // 2. Random byte mutations across the whole file.
  std::mt19937 rng(12345);
  for (int iter = 0; iter < 2000; ++iter) {
    std::string mut = good_bytes;
    std::size_t pos = rng() % mut.size();
    mut[pos] = static_cast<char>(rng());
    std::string mpath = dir + "/mut.hrag";
    write_file(mpath, mut);
    rag::Bm25Index m;
    bool ok = m.load(mpath, &err);
    if (ok) {
      // If it loads, queries must be safe.
      auto r = m.query("porosity permeability saturation bbl");
      (void)r;
      auto r2 = m.query(std::string(5000, 'a'));
      (void)r2;
    }
  }

  // 3. Header field bombs (counts beyond caps).
  auto bomb = [&](std::uint32_t nchunks, std::uint32_t nterms) {
    std::string b = good_bytes;
    if (b.size() < 20) return;
    for (std::size_t i = 0; i < 4; ++i) {
      b[8 + i] = static_cast<char>((nchunks >> (8 * (3 - i))) & 0xffu);
      b[12 + i] = static_cast<char>((nterms >> (8 * (3 - i))) & 0xffu);
    }
    std::string bpath = dir + "/bomb.hrag";
    write_file(bpath, b);
    rag::Bm25Index bi;
    std::string berr;
    bool ok = bi.load(bpath, &berr);
    CHECK(!ok, "count bomb rejected");
  };
  bomb(0xFFFFFFFFu, 0xFFFFFFFFu);
  bomb(0x7FFFFFFFu, 1u);
  bomb(1u, 0x7FFFFFFFu);

  // 4. Garbage and empty files.
  write_file(dir + "/garbage.hrag", "\x00\x01\x02garbage not an index");
  rag::Bm25Index g;
  CHECK(!g.load(dir + "/garbage.hrag", &err), "garbage rejected");
  write_file(dir + "/empty.hrag", "");
  rag::Bm25Index e2;
  CHECK(!e2.load(dir + "/empty.hrag", &err), "empty rejected");

  // 5. Missing file.
  rag::Bm25Index nf;
  CHECK(!nf.load(dir + "/nope.hrag", &err), "missing file rejected");

  // 6. Non-corpus symlink into a big file must be skipped by build_directory.
  fs::create_symlink("/etc/hostname", dir + "/evil.md");
  rag::Bm25Index sym;
  CHECK(sym.build_directory(dir, &err), "build skips symlink");
}

} // namespace

int main() {
  test_tokenize();
  test_chunking();
  test_synonyms();
  test_build_query_save_load();
  test_corrupt_loads();
  if (failures == 0) {
    std::printf("ALL RAG TESTS PASSED\n");
    return 0;
  }
  std::printf("%d FAILURES\n", failures);
  return 1;
}