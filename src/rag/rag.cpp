#include "haql/rag/rag.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>
#include <unordered_set>

namespace haql::rag {
namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kFormatMagic = 0x52415631u; // "RAV1" big-endian
constexpr std::uint32_t kFormatVersion = 1;
constexpr double kK1 = 1.5;
constexpr double kB = 0.75;

const std::unordered_map<std::string_view, std::vector<std::string_view>>&
synonym_table() {
  static const std::unordered_map<std::string_view, std::vector<std::string_view>> table = {
      {"bbl", {"bbl", "barrel", "stb"}},
      {"barrel", {"barrel", "bbl", "stb"}},
      {"stb", {"stb", "barrel", "bbl"}},
      {"phi", {"phi", "porosity"}},
      {"porosity", {"porosity", "phi"}},
      {"sw", {"sw", "water", "saturation"}},
      {"sg", {"sg", "gas", "saturation"}},
      {"so", {"so", "oil", "saturation"}},
      {"kr", {"kr", "relative", "permeability"}},
      {"md", {"md", "millidarcy", "permeability"}},
      {"scf", {"scf", "standard", "cubic", "feet"}},
      {"eos", {"eos", "equation", "of", "state"}},
      {"wc", {"wc", "water", "cut"}},
      {"pv", {"pv", "pore", "volume"}},
      {"ogip", {"ogip", "original", "gas", "in", "place"}},
      {"ooip", {"ooip", "original", "oil", "in", "place"}},
  };
  return table;
}

bool is_alnum_ascii(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

const std::unordered_set<std::string_view>& stopwords() {
  static const std::unordered_set<std::string_view> set = {
      "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
      "have", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
      "to", "was", "what", "when", "where", "which", "who", "will", "with",
      "you", "your", "i", "we", "they", "he", "she", "its", "their", "there",
      "than", "then", "so", "not", "no", "but", "if", "do", "does", "did",
      "can", "could", "would", "should", "may", "might", "shall", "must",
      "about", "into", "over", "under", "after", "before", "between",
      "through", "during", "without", "again", "few", "more", "most", "other",
      "some", "such", "only", "own", "same", "too", "very", "just", "also",
  };
  return set;
}


std::string trim(std::string_view s) {
  std::size_t b = 0;
  std::size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                   s[e - 1] == '\n'))
    --e;
  return std::string(s.substr(b, e - b));
}

/// Strict bounds-checked reader over an in-memory buffer.
class Reader {
 public:
  explicit Reader(std::string_view data) : data_(data) {}

  bool remaining(std::size_t n) const { return n <= data_.size() - pos_; }

  bool read_u32(std::uint32_t* out) {
    if (!remaining(4)) return false;
    std::uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) v = static_cast<std::uint32_t>(v << 8) |
                                             static_cast<std::uint8_t>(data_[pos_ + i]);
    pos_ += 4;
    *out = v;
    return true;
  }

  bool read_u64(std::uint64_t* out) {
    if (!remaining(8)) return false;
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v = (v << 8) | static_cast<std::uint8_t>(data_[pos_ + i]);
    pos_ += 8;
    *out = v;
    return true;
  }

  bool read_bytes(std::size_t n, std::string* out) {
    if (!remaining(n)) return false;
    out->assign(data_.substr(pos_, n));
    pos_ += n;
    return true;
  }

 private:
  std::string_view data_;
  std::size_t pos_ = 0;
};

} // namespace

std::vector<std::string> tokenize(std::string_view text) {
  std::vector<std::string> out;
  std::string tok;
  tok.reserve(16);
  for (char c0 : text) {
    auto c = static_cast<unsigned char>(c0);
    if (is_alnum_ascii(c)) {
      if (tok.size() < kMaxTokenLen) tok.push_back(static_cast<char>(c));
    } else if (!tok.empty()) {
      std::transform(tok.begin(), tok.end(), tok.begin(),
                     [](unsigned char x) { return static_cast<char>(std::tolower(x)); });
      if (!stopwords().count(tok)) out.push_back(std::move(tok));
      tok.clear();
      if (out.size() >= kMaxTokensPerDoc) break;
    }
  }
  if (!tok.empty()) {
    std::transform(tok.begin(), tok.end(), tok.begin(),
                   [](unsigned char x) { return static_cast<char>(std::tolower(x)); });
    if (!stopwords().count(tok)) out.push_back(std::move(tok));
  }
  return out;
}

std::vector<Chunk> chunk_markdown(const std::string& doc_id, std::string_view text,
                                  std::size_t max_chunk_chars) {
  std::vector<Chunk> out;
  if (max_chunk_chars == 0) max_chunk_chars = 2048;

  std::string section;
  std::string buf;
  buf.reserve(max_chunk_chars + 64);
  std::size_t chunk_index = 0;

  auto flush = [&]() {
    std::string t = trim(buf);
    if (!t.empty() && out.size() < kMaxChunks) {
      out.push_back(Chunk{doc_id, section, chunk_index++, std::move(t)});
    }
    buf.clear();
  };

  std::size_t line_start = 0;
  while (line_start <= text.size() && out.size() < kMaxChunks) {
    std::size_t line_end = text.find('\n', line_start);
    std::string line = std::string(text.substr(
        line_start, (line_end == std::string_view::npos) ? text.size() - line_start
                                                         : line_end - line_start));
    if (line_end == std::string_view::npos) {
      line_start = text.size() + 1;
    } else {
      line_start = line_end + 1;
    }

    std::size_t h = 0;
    while (h < line.size() && line[h] == '#') ++h;
    bool is_heading = h > 0 && h < line.size() && (line[h] == ' ' || line[h] == '\t');
    if (is_heading) {
      flush();
      std::string t = trim(line.substr(h));
      if (t.size() > kMaxMetaLen) t.resize(kMaxMetaLen);
      section = std::move(t);
      continue;
    }

    // Hard-split an oversized line at a word boundary.
    while (line.size() > max_chunk_chars) {
      std::size_t cut = max_chunk_chars;
      std::size_t last_space = line.rfind(' ', cut);
      if (last_space != std::string::npos && last_space > max_chunk_chars / 2) cut = last_space;
      std::string head = line.substr(0, cut);
      line = line.substr(cut);
      if (!buf.empty()) {
        buf.push_back('\n');
        buf.append(head);
        flush();
      } else {
        buf = std::move(head);
        flush();
      }
    }

    if (!line.empty()) {
      if (buf.size() + line.size() + 1 > max_chunk_chars && !buf.empty()) flush();
      if (!buf.empty()) buf.push_back('\n');
      buf.append(line);
    }
  }
  flush();
  return out;
}

std::vector<std::string_view> expand_token(std::string_view token) {
  auto it = synonym_table().find(token);
  if (it == synonym_table().end()) return {token};
  return it->second;
}

// ── Bm25Index ──────────────────────────────────────────────────────────────

void Bm25Index::build(std::vector<Chunk> chunks) {
  chunks_ = std::move(chunks);
  terms_.clear();
  chunk_lens_.clear();
  total_terms_ = 0;

  chunk_lens_.reserve(chunks_.size());
  std::size_t total_len = 0;
  for (std::size_t ci = 0; ci < chunks_.size(); ++ci) {
    std::vector<std::string> toks = tokenize(chunks_[ci].text);
    chunk_lens_.push_back(toks.size());
    total_len += toks.size();
    total_terms_ += toks.size();
    for (const std::string& t : toks) {
      Term& term = terms_[t];
      if (term.postings.empty() || term.postings.back().first != ci) {
        if (term.df < kMaxPostingsPerTerm) {
          term.postings.emplace_back(static_cast<std::uint32_t>(ci), 1);
          ++term.df;
        }
      } else {
        ++term.postings.back().second;
      }
    }
  }
  avg_dl_ = chunks_.empty()
                ? 0.0
                : static_cast<double>(total_len) / static_cast<double>(chunks_.size());
}

bool Bm25Index::build_directory(const std::string& dir, std::string* err) {
  std::error_code ec;
  fs::path p(dir);
  if (!fs::is_directory(p, ec) || ec) {
    if (err) *err = "not a directory: " + dir;
    return false;
  }

  std::vector<Chunk> all;
  for (const auto& entry : fs::directory_iterator(p, ec)) {
    if (ec) break;
    const fs::path& path = entry.path();
    if (entry.is_symlink(ec) || ec) continue;       // no symlink traversal
    if (!entry.is_regular_file(ec) || ec) continue; // only regular files
    if (path.extension() != ".md") continue;        // only markdown corpus

    std::error_code fec;
    std::uintmax_t sz = fs::file_size(path, fec);
    if (fec || sz > kMaxDocSize) continue; // per-file size cap

    std::ifstream in(path, std::ios::binary);
    if (!in) continue;
    std::string data(static_cast<std::size_t>(sz), '\0');
    in.read(data.data(), static_cast<std::streamsize>(sz));
    if (in.gcount() != static_cast<std::streamsize>(sz)) continue;

    std::vector<Chunk> chunks = chunk_markdown(path.filename().string(), data);
    std::size_t room = kMaxChunks - all.size();
    if (chunks.size() > room) chunks.resize(room);
    all.insert(all.end(), chunks.begin(), chunks.end());
    if (all.size() >= kMaxChunks) break;
  }
  if (all.empty()) {
    if (err) *err = "no markdown corpus found in: " + dir;
    return false;
  }
  build(std::move(all));
  return true;
}

bool Bm25Index::fail_save(const std::string& tmp, std::string* err) {
  std::error_code ec;
  fs::remove(tmp, ec);
  if (err) *err = "failed to write index";
  return false;
}

bool Bm25Index::save(const std::string& path, std::string* err) const {
  std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "cannot open temp file: " + tmp;
    return false;
  }

  auto put_u32 = [](std::string* b, std::uint32_t v) {
    b->push_back(static_cast<char>((v >> 24) & 0xffu));
    b->push_back(static_cast<char>((v >> 16) & 0xffu));
    b->push_back(static_cast<char>((v >> 8) & 0xffu));
    b->push_back(static_cast<char>(v & 0xffu));
  };
  auto put_u64 = [](std::string* b, std::uint64_t v) {
    for (int i = 7; i >= 0; --i) b->push_back(static_cast<char>((v >> (8 * i)) & 0xffu));
  };
  auto wr = [&out](const char* bytes, std::streamsize n) {
    out.write(bytes, n);
    return static_cast<bool>(out);
  };

  std::string hdr;
  hdr.reserve(20);
  hdr.append("RAV1");
  put_u32(&hdr, kFormatVersion);
  put_u32(&hdr, static_cast<std::uint32_t>(chunks_.size()));
  put_u32(&hdr, static_cast<std::uint32_t>(terms_.size()));
  std::uint64_t avg_bits = 0;
  static_assert(sizeof(avg_bits) == sizeof(avg_dl_));
  std::memcpy(&avg_bits, &avg_dl_, sizeof(avg_bits));
  put_u64(&hdr, avg_bits);
  if (!wr(hdr.data(), static_cast<std::streamsize>(hdr.size())))
    return fail_save(tmp, err);

  for (const Chunk& c : chunks_) {
    std::string rec;
    rec.reserve(12 + c.doc_id.size() + c.section.size() + c.text.size());
    put_u32(&rec, static_cast<std::uint32_t>(c.doc_id.size()));
    rec.append(c.doc_id);
    put_u32(&rec, static_cast<std::uint32_t>(c.section.size()));
    rec.append(c.section);
    put_u32(&rec, static_cast<std::uint32_t>(c.text.size()));
    rec.append(c.text);
    if (!wr(rec.data(), static_cast<std::streamsize>(rec.size())))
      return fail_save(tmp, err);
  }

  std::vector<std::string_view> keys;
  keys.reserve(terms_.size());
  for (const auto& kv : terms_) keys.push_back(kv.first);
  std::sort(keys.begin(), keys.end());

  for (std::string_view key : keys) {
    const Term& t = terms_.at(std::string(key));
    std::string rec;
    rec.reserve(8 + key.size() + t.postings.size() * 8);
    put_u32(&rec, static_cast<std::uint32_t>(key.size()));
    rec.append(key);
    put_u32(&rec, t.df);
    for (const auto& p : t.postings) {
      put_u32(&rec, p.first);
      put_u32(&rec, p.second);
    }
    if (!wr(rec.data(), static_cast<std::streamsize>(rec.size())))
      return fail_save(tmp, err);
  }
  out.flush();
  if (!out) return fail_save(tmp, err);

  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) {
    if (err) *err = "cannot rename temp index into place: " + ec.message();
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

bool Bm25Index::load(const std::string& path, std::string* err) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    if (err) *err = "cannot open index: " + path;
    return false;
  }
  std::streamoff size = in.tellg();
  if (size < 0 || static_cast<std::uintmax_t>(size) > kMaxDocSize) {
    if (err) *err = "index file too large or unreadable";
    return false;
  }
  in.seekg(0);
  std::string data(static_cast<std::size_t>(size), '\0');
  in.read(data.data(), size);
  if (in.gcount() != size) {
    if (err) *err = "short read on index file";
    return false;
  }

  Reader r(data);
  std::uint32_t magic = 0, version = 0, nchunks = 0, nterms = 0;
  if (!r.read_u32(&magic) || magic != kFormatMagic) {
    if (err) *err = "bad magic (not a haql-rag index)";
    return false;
  }
  if (!r.read_u32(&version) || version != kFormatVersion) {
    if (err) *err = "unsupported index version";
    return false;
  }
  std::uint64_t avg_bits = 0;
  if (!r.read_u32(&nchunks) || !r.read_u32(&nterms) || !r.read_u64(&avg_bits)) {
    if (err) *err = "truncated header";
    return false;
  }
  if (nchunks > kMaxChunks || nterms > kMaxTerms) {
    if (err) *err = "index counts exceed limits";
    return false;
  }
  double avg_dl = 0.0;
  std::memcpy(&avg_dl, &avg_bits, sizeof(avg_dl));

  std::vector<Chunk> chunks;
  chunks.reserve(nchunks);
  for (std::uint32_t i = 0; i < nchunks; ++i) {
    std::uint32_t n1 = 0, n2 = 0, n3 = 0;
    std::string id, sec, txt;
    if (!r.read_u32(&n1) || n1 > kMaxMetaLen || !r.read_bytes(n1, &id) ||
        !r.read_u32(&n2) || n2 > kMaxMetaLen || !r.read_bytes(n2, &sec) ||
        !r.read_u32(&n3) || n3 > kMaxDocSize || !r.read_bytes(n3, &txt)) {
      if (err) *err = "corrupt chunk record";
      return false;
    }
    chunks.push_back(Chunk{std::move(id), std::move(sec), i, std::move(txt)});
  }

  std::unordered_map<std::string, Term> terms;
  terms.reserve(nterms);
  for (std::uint32_t i = 0; i < nterms; ++i) {
    std::uint32_t tlen = 0, df = 0;
    std::string key;
    if (!r.read_u32(&tlen) || tlen == 0 || tlen > kMaxTokenLen ||
        !r.read_bytes(tlen, &key) || !r.read_u32(&df) || df > kMaxPostingsPerTerm) {
      if (err) *err = "corrupt term record";
      return false;
    }
    Term t;
    t.df = df;
    t.postings.reserve(df);
    std::uint32_t prev = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t p = 0; p < df; ++p) {
      std::uint32_t cidx = 0, tf = 0;
      if (!r.read_u32(&cidx) || !r.read_u32(&tf) || cidx >= nchunks || tf == 0 ||
          (prev != std::numeric_limits<std::uint32_t>::max() && cidx <= prev)) {
        if (err) *err = "corrupt posting record";
        return false;
      }
      prev = cidx;
      t.postings.emplace_back(cidx, tf);
    }
    terms.emplace(std::move(key), std::move(t));
  }

  chunks_ = std::move(chunks);
  terms_ = std::move(terms);
  avg_dl_ = avg_dl;
  total_terms_ = 0;
  chunk_lens_.clear();
  chunk_lens_.reserve(chunks_.size());
  for (const Chunk& c : chunks_) {
    chunk_lens_.push_back(tokenize(c.text).size());
    total_terms_ += chunk_lens_.back();
  }
  return true;
}

QueryResult Bm25Index::query(std::string_view text, std::size_t top_k) const {
  QueryResult res;
  if (chunks_.empty() || top_k == 0) return res;

  std::string q = trim(text);
  if (q.empty()) return res;
  if (q.size() > kMaxQueryLen) q.resize(kMaxQueryLen);

  std::vector<std::string> qterms = tokenize(q);
  std::vector<std::string> expanded;
  expanded.reserve(qterms.size() * 3);
  for (const std::string& t : qterms) {
    for (std::string_view s : expand_token(t)) expanded.push_back(std::string(s));
  }
  res.query_terms = expanded.size();
  if (expanded.empty() || avg_dl_ <= 0.0) return res;

  std::vector<double> scores(chunks_.size(), 0.0);
  for (const std::string& t : expanded) {
    auto it = terms_.find(t);
    if (it == terms_.end()) continue;
    const Term& term = it->second;
    double idfv = idf(term);
    if (idfv <= 0.0) continue;
    for (const auto& [cidx, tf] : term.postings) {
      double dl = static_cast<double>(chunk_tokens_of(cidx));
      scores[cidx] += idfv * static_cast<double>(tf) * (kK1 + 1.0) /
                      (static_cast<double>(tf) + kK1 * (1.0 - kB + kB * dl / avg_dl_));
    }
  }

  std::vector<std::size_t> order(scores.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::size_t nkeep = std::min(top_k, order.size());
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(nkeep), order.end(),
                    [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });

  for (std::size_t i = 0; i < nkeep; ++i) {
    std::size_t c = order[i];
    if (scores[c] <= 0.0) break;
    res.hits.push_back(Hit{c, scores[c], &chunks_[c]});
  }
  return res;
}

double Bm25Index::idf(const Term& t) const {
  double n = static_cast<double>(chunks_.size());
  double df = static_cast<double>(t.df);
  return std::log(1.0 + (n - df + 0.5) / (df + 0.5));
}

std::size_t Bm25Index::chunk_tokens_of(std::size_t c) const {
  return c < chunk_lens_.size() ? chunk_lens_[c] : 0;
}

} // namespace haql::rag