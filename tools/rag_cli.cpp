#include "haql/rag/rag.h"

#include <cstdio>
#include <iostream>
#include <string>

namespace {

void usage() {
  std::printf(
      "haql-rag — lightweight BM25 retrieval for the haql knowledge corpus\n"
      "\n"
      "usage:\n"
      "  haql-rag index <corpus-dir> <index-file>      build index from *.md files\n"
      "  haql-rag query <index-file> \"<question>\" [-k N] [--json]\n"
      "  haql-rag info <index-file>                    index statistics\n"
      "\n"
      "options:\n"
      "  -k N       number of results (default 5)\n"
      "  --json     machine-readable output\n"
      "\n"
      "security: corpus files are size-capped (16 MiB), symlinks are skipped,\n"
      "the binary format is fully validated on load, queries are bounded.\n");
}

int cmd_index(int argc, char** argv) {
  if (argc < 4) {
    usage();
    return 2;
  }
  haql::rag::Bm25Index idx;
  std::string err;
  if (!idx.build_directory(argv[2], &err)) {
    std::fprintf(stderr, "haql-rag: index failed: %s\n", err.c_str());
    return 1;
  }
  if (!idx.save(argv[3], &err)) {
    std::fprintf(stderr, "haql-rag: save failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("indexed %zu chunks, %zu terms, avg_dl %.2f -> %s\n", idx.num_chunks(),
              idx.num_terms(), idx.avg_dl(), argv[3]);
  return 0;
}

int cmd_query(int argc, char** argv) {
  if (argc < 4) {
    usage();
    return 2;
  }
  std::size_t k = 5;
  bool json = false;
  std::string question;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-k" && i + 1 < argc) {
      k = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--json") {
      json = true;
    } else if (!question.empty()) {
      question += " ";
      question += a;
    } else {
      question = a;
    }
  }

  haql::rag::Bm25Index idx;
  std::string err;
  if (!idx.load(argv[2], &err)) {
    std::fprintf(stderr, "haql-rag: load failed: %s\n", err.c_str());
    return 1;
  }
  haql::rag::QueryResult res = idx.query(question, k);
  if (json) {
    std::printf("{\"query\":\"%s\",\"query_terms\":%zu,\"hits\":[", question.c_str(),
                res.query_terms);
    for (std::size_t i = 0; i < res.hits.size(); ++i) {
      const haql::rag::Hit& h = res.hits[i];
      std::printf(
          "%s{\"chunk\":%zu,\"score\":%.4f,\"doc\":\"%s\",\"section\":\"%s\",\"text\":\"",
          i ? "," : "", h.chunk_index, h.score, h.chunk->doc_id.c_str(),
          h.chunk->section.c_str());
      for (char c : h.chunk->text) {
        auto uc = static_cast<unsigned char>(c);
        if (uc >= 0x20 && c != '"' && c != '\\')
          std::putchar(c);
        else
          std::printf("\\u%04x", static_cast<unsigned int>(uc));
      }
      std::printf("\"}");
    }
    std::printf("]}\n");
    return 0;
  }

  if (res.hits.empty()) {
    std::printf("no results for: %s\n", question.c_str());
    return 0;
  }
  std::printf("top %zu of %zu for \"%s\":\n", res.hits.size(), res.query_terms,
              question.c_str());
  for (std::size_t i = 0; i < res.hits.size(); ++i) {
    const haql::rag::Hit& h = res.hits[i];
    std::printf("[%zu] %.4f  %s / %s\n", i + 1, h.score, h.chunk->doc_id.c_str(),
                h.chunk->section.c_str());
    std::printf("    %s\n", h.chunk->text.substr(0, 180).c_str());
  }
  return 0;
}

int cmd_info(int argc, char** argv) {
  if (argc < 3) {
    usage();
    return 2;
  }
  haql::rag::Bm25Index idx;
  std::string err;
  if (!idx.load(argv[2], &err)) {
    std::fprintf(stderr, "haql-rag: load failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("chunks: %zu\nterms: %zu\navg_dl: %.2f\n", idx.num_chunks(),
              idx.num_terms(), idx.avg_dl());
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "index") return cmd_index(argc, argv);
  if (cmd == "query") return cmd_query(argc, argv);
  if (cmd == "info") return cmd_info(argc, argv);
  usage();
  return 2;
}