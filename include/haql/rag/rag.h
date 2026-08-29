#ifndef RESPIN_RAG_RAG_H
#define RESPIN_RAG_RAG_H

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace haql::rag {

// ── Hard resource caps (defense against allocation bombs) ─────────────────
inline constexpr std::size_t kMaxDocSize = 16 * 1024 * 1024;   // 16 MiB per file
inline constexpr std::size_t kMaxChunks = 1'000'000;           // total chunks
inline constexpr std::size_t kMaxTerms = 5'000'000;            // vocabulary
inline constexpr std::size_t kMaxTokenLen = 64;                // token bytes
inline constexpr std::size_t kMaxTokensPerDoc = 1'000'000;
inline constexpr std::size_t kMaxQueryLen = 4096;
inline constexpr std::size_t kMaxMetaLen = 256;                // doc id / section
inline constexpr std::size_t kMaxPostingsPerTerm = 1'000'000;

/// A retrieved chunk of corpus text with provenance.
struct Chunk {
  std::string doc_id;    // source file name
  std::string section;   // nearest heading, e.g. "Permeability (k)"
  std::size_t index = 0; // chunk ordinal within the document
  std::string text;      // chunk body
};

/// One scoring hit from a query.
struct Hit {
  std::size_t chunk_index = 0;
  double score = 0.0;
  const Chunk* chunk = nullptr;
};

/// A ranked retrieval result.
struct QueryResult {
  std::vector<Hit> hits;
  std::size_t query_terms = 0; // after synonym expansion
};

/// Lowercases, splits on non-alphanumeric bytes, drops non-ASCII bytes
/// (safe on arbitrary input, no locale dependence). Bounded output.
std::vector<std::string> tokenize(std::string_view text);

/// Splits markdown text into section-aware chunks. Headings (`#`/`##`/`###`)
/// start a new chunk; oversized chunks are hard-split at word boundaries.
/// Returns at most kMaxChunks chunks.
std::vector<Chunk> chunk_markdown(const std::string& doc_id, std::string_view text,
                                  std::size_t max_chunk_chars = 2048);

/// Constant-scaled synonym expansion table (barrel/bbl/STB, phi/porosity, ...).
/// Returns all known surface forms for a lowercase token (itself included).
std::vector<std::string_view> expand_token(std::string_view token);

/// In-memory BM25 index (k1 = 1.5, b = 0.75). Thread-safe after construction.
class Bm25Index {
 public:
  Bm25Index() = default;
  ~Bm25Index() = default;
  Bm25Index(const Bm25Index&) = delete;
  Bm25Index& operator=(const Bm25Index&) = delete;

  /// Replaces contents with an index built from the given chunks.
  void build(std::vector<Chunk> chunks);

  /// Scans a directory for `*.md` files (regular files only, symlinks
  /// skipped), reads them with a per-file size cap, and builds the index.
  /// On failure `err` is filled and the index is left unchanged.
  bool build_directory(const std::string& dir, std::string* err);

  /// Persists the index. Writes to a temp file then atomically renames
  /// into place; the target file is never left partially written.
  bool save(const std::string& path, std::string* err) const;

  /// Loads and fully validates a persisted index. Every read is
  /// bounds-checked against the file size; counts are capped before
  /// allocation; a corrupt or malicious file yields an error, never UB.
  bool load(const std::string& path, std::string* err);

  /// Ranked top-k retrieval with synonym-expanded query terms.
  QueryResult query(std::string_view text, std::size_t top_k = 5) const;

  std::size_t num_chunks() const { return chunks_.size(); }
  std::size_t num_terms() const { return terms_.size(); }
  double avg_dl() const { return avg_dl_; }

 private:
  struct Term {
    std::uint32_t df = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> postings; // (chunk, tf)
  };

  static bool fail_save(const std::string& tmp, std::string* err);
  double idf(const Term& t) const;
  std::size_t chunk_tokens_of(std::size_t c) const;

  std::vector<Chunk> chunks_;
  std::vector<std::size_t> chunk_lens_; // token count per chunk
  std::unordered_map<std::string, Term> terms_;
  double avg_dl_ = 0.0;
  std::size_t total_terms_ = 0;
};

} // namespace haql::rag

#endif