#pragma once

#include "common.h"

#include <memory>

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

// One dictionary per sequence. Only confirmed prompt tokens can create rules.
class common_hyperword_dictionary {
public:
    common_hyperword_dictionary(const common_params_speculative_hyperword & params, int32_t ceiling);
    common_hyperword_dictionary(common_hyperword_dictionary &&) noexcept;
    ~common_hyperword_dictionary();

    // Prime the dictionary before sampling and return the retained prompt length.
    size_t warmup(const llama_tokens & prompt);
    void draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result, int32_t minimum = 1);
    void accept(uint16_t accepted);

private:
    struct state;
    std::unique_ptr<state> dict;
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
