#pragma once

#include "common.h"

// Private references never enter a model batch. size() counts the original positions.
class common_hyperword_prompt {
public:
    static constexpr int32_t window = 512;

    void assign(llama_tokens tokens, bool compress);
    size_t size() const { return count; }
    size_t words() const { return data.size(); }
    void clear();
    const llama_tokens & expand();

    static void draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result);

private:
    size_t count = 0;
    llama_tokens data;
};

// Immutable between build() and the next document. Token offsets survive vector reallocations.
class common_hyperword_corpus {
public:
    common_hyperword_corpus() = default;
    common_hyperword_corpus(const common_hyperword_corpus &) = default;
    common_hyperword_corpus & operator=(const common_hyperword_corpus &) = default;
    common_hyperword_corpus(common_hyperword_corpus && other) noexcept;
    common_hyperword_corpus & operator=(common_hyperword_corpus && other) noexcept;

    void clear();
    void add_document(const llama_tokens & tokens);
    void build();

    bool save_to_file(const std::string & path, uint64_t vocab_hash) const;
    bool load_from_file(const std::string & path, uint64_t vocab_hash);
    bool load_from_file(const std::string & path, uint64_t vocab_hash, uint32_t n_vocab);

    // Reserve budget tokens in the caller's output for allocation-free drafting.
    void draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result) const;

    bool empty() const { return data.empty(); }
    size_t size() const { return data.size() - (docs ? docs - 1 : 0); }
    size_t documents() const { return docs; }
    size_t entries3() const { return triples.used; }
    size_t entries4() const { return quads.used; }

private:
    struct index {
        std::vector<uint32_t> slots;
        size_t used = 0;
    };

    llama_tokens data;
    size_t docs = 0;
    index triples;
    index quads;
};
