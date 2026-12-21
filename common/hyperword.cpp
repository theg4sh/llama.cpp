#include "hyperword.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace {

constexpr uint32_t window = common_hyperword_prompt::window;

struct word {
    int32_t id;
    uint16_t width;
    uint16_t distance;
};

struct pair_key {
    int32_t left;
    int32_t right;
};

struct phrase {
    uint32_t start = 0;
    uint32_t width = 0;
    uint32_t words = 0;
};

// Each token inserts at most one pair. Occupied slots intern ordered joins in this block.
static phrase scan(const llama_token * tokens, uint32_t n, llama_token last, llama_token * packed) {
    constexpr uint32_t slots = 2 * window;
    static_assert((slots & (slots - 1)) == 0, "power of two required");
    uint16_t first_end[slots] = {};
    pair_key keys[slots];
    word stack[window];
    uint32_t depth = 0;
    phrase best;

    for (uint32_t i = 0; i < n; ++i) {
        word w = { tokens[i], 1, 0 };
        while (depth > 0) {
            const word a = stack[depth - 1];
            const uint32_t hash = uint32_t(a.id) * 0x9e3779b1u + uint32_t(w.id) * 0x85ebca77u;
            uint32_t slot = (hash ^ (hash >> 16)) & (slots - 1);
            while (first_end[slot] && (keys[slot].left != a.id || keys[slot].right != w.id)) {
                slot = (slot + 1) & (slots - 1);
            }
            if (!first_end[slot]) {
                first_end[slot] = i + 1;
                keys[slot] = { a.id, w.id };
                break;
            }

            --depth;
            w = { -1 - int32_t(slot), uint16_t(a.width + w.width), uint16_t(i + 1 - first_end[slot]) };
            // The input slice is the exact expansion of the join, including nested words.
            const uint32_t start = i + 1 - w.width;
            if (!packed && start >= 2 && w.width >= best.width && tokens[start - 2] == tokens[n - 1] && tokens[start - 1] == last) {
                best = { start, w.width };
            }
        }
        stack[depth++] = w;
    }

    if (packed) {
        for (uint32_t i = 0; i < depth; ++i) {
            const word w = stack[i];
            packed[i] = w.id >= 0 ? w.id : -int32_t((w.distance - 1) * window + w.width);
        }
    }
    best.words = depth;
    return best;
}

} // namespace

void common_hyperword_prompt::assign(llama_tokens tokens, bool compress) {
    count = tokens.size();
    if (!compress || std::any_of(tokens.begin(), tokens.end(), [](llama_token t) { return t < 0; })) {
        data = std::move(tokens);
        return;
    }

    size_t written = 0;
    for (size_t i = 0; i < count; ) {
        const uint32_t n = std::min<size_t>(window, count - i);
        written += scan(tokens.data() + i, n, LLAMA_TOKEN_NULL, tokens.data() + written).words;
        i += n;
    }
    if (written < count) {
        tokens.resize(written);
        tokens.shrink_to_fit();
    }
    data = std::move(tokens);
}

void common_hyperword_prompt::clear() {
    count = 0;
    data.clear();
}

const llama_tokens & common_hyperword_prompt::expand() {
    if (data.size() == count) {
        return data;
    }
    llama_tokens tokens;
    tokens.reserve(count);
    for (const llama_token w : data) {
        if (w >= 0) {
            tokens.push_back(w);
            continue;
        }
        const uint32_t bits = uint32_t(-1 - w);
        const uint32_t distance = bits / window + 1;
        const uint32_t width = bits % window + 1;
        GGML_ASSERT(distance <= tokens.size() && width <= count - tokens.size());
        for (uint32_t i = 0; i < width; ++i) {
            tokens.push_back(tokens[tokens.size() - distance]);
        }
    }
    GGML_ASSERT(tokens.size() == count);
    data = std::move(tokens);
    return data;
}

void common_hyperword_prompt::draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result) {
    if (budget <= 0 || last < 0 || prompt.size() < 4) {
        return;
    }
    const uint32_t n = std::min<size_t>(window, prompt.size());
    const llama_token * tokens = prompt.data() + (prompt.size() - n);
    if (std::any_of(tokens, tokens + n, [](llama_token t) { return t < 0; })) {
        return;
    }
    const phrase best = scan(tokens, n, last, nullptr);
    const uint32_t len = std::min<uint32_t>(best.width, budget);
    result.insert(result.end(), tokens + best.start, tokens + best.start + len);
}
