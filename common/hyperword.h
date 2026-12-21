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
