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
    void draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result);
    void accept(uint16_t accepted);

private:
    struct state;
    std::unique_ptr<state> dict;
};
