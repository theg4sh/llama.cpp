#include "ngram-map.h"

#include <stdexcept>

static llama_tokens draft(common_ngram_map & map, const llama_tokens & history, llama_token last = 2) {
    llama_tokens result;
    common_ngram_map_draft(map, history, last, result);
    return result;
}

int main() {
    const llama_tokens a = {3, 4};
    const llama_tokens b = {7, 8};

    for (int32_t min_hits : {-1, 0, 65536, 65537}) {
        const common_params_speculative_ngram_map config{1, 1, min_hits};
        try {
            common_ngram_simple_draft(config, {1, 2}, 1);
            GGML_ABORT("accepted invalid simple ngram threshold");
        } catch (const std::invalid_argument &) {
        }
        try {
            common_ngram_map map(1, 1, true, config.min_hits);
            GGML_ABORT("accepted invalid ngram map threshold");
        } catch (const std::invalid_argument &) {
        }
    }

    llama_tokens repeated(UINT16_MAX, 1);
    common_ngram_map saturated(1, 1, true, UINT16_MAX);
    GGML_ASSERT(draft(saturated, repeated, 1).empty());
    repeated.push_back(1);
    GGML_ASSERT(draft(saturated, repeated, 1) == llama_tokens{1});
    repeated.push_back(1);
    GGML_ASSERT(draft(saturated, repeated, 1) == llama_tokens{1});

    GGML_ASSERT(common_ngram_simple_draft({2, 2, 2}, {1, 2, 3, 4, 1}, 2).empty());
    GGML_ASSERT(common_ngram_simple_draft({2, 2, 2}, {1, 2, 3, 4, 1, 2, 7, 8, 1}, 2) == b);
    GGML_ASSERT(common_ngram_simple_draft({2, 1, 1}, {1, 2, 3, 1}, 2) == llama_tokens{3});
    GGML_ASSERT(common_ngram_simple_draft({1, 2, 1}, {2, 3, 4}, 2) == a);
    GGML_ASSERT(common_ngram_simple_draft({2, 2, 1}, {}, 2).empty());

    for (bool key_only : {true, false}) {
        common_ngram_map map(2, 2, key_only, 2);
        llama_tokens history = {0, 1, 2, 3, 4, 0, 0, 1};
        common_ngram_map_begin(map, history);
        GGML_ASSERT(draft(map, history).empty());
        GGML_ASSERT(draft(map, history).empty());
        history.insert(history.end(), {2, 3, 4, 1});
        GGML_ASSERT(draft(map, history) == a);

        // A new prompt can replace an equal-length history.
        history = {0, 5, 6, 7, 8, 0, 5, 6, 7, 8, 0, 5};
        common_ngram_map_begin(map, history);
        GGML_ASSERT(draft(map, history, 6) == b);

        // A context shift may shorten the history without a new begin.
        GGML_ASSERT(draft(map, {5, 6, 7, 8, 5, 6, 7, 8, 5}, 6) == b);
    }

    common_ngram_map values(2, 2, false, 1);
    llama_tokens history = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 7, 8, 0, 0, 1};
    common_ngram_map_begin(values, history);
    // The last continuation is the minority. Repeated lookups must not recount it.
    GGML_ASSERT(draft(values, history) == a);
    GGML_ASSERT(draft(values, history) == a);
    history.insert(history.end(), {2, 7, 8, 1});
    GGML_ASSERT(draft(values, history).empty());

    for (bool key_only : {true, false}) {
        common_ngram_map adaptive(1, 4, key_only, 1);
        history = {10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34, 40, 41, 42, 43, 44};
        common_ngram_map_begin(adaptive, history);
        llama_tokens clipped;
        common_ngram_map_draft(adaptive, history, 40, clipped, 1);
        GGML_ASSERT(clipped == llama_tokens{41});
        common_ngram_map_accept(adaptive, 1);
        GGML_ASSERT(draft(adaptive, history, 40).size() == 4);
        common_ngram_map_accept(adaptive, 4);

        GGML_ASSERT(draft(adaptive, history, 10).size() == 4);
        common_ngram_map_accept(adaptive, 0);
        GGML_ASSERT(draft(adaptive, history, 20).size() == 4);
        common_ngram_map_accept(adaptive, 0);
        GGML_ASSERT(draft(adaptive, history, 30).size() == 4);
        common_ngram_map_accept(adaptive, 0);
        GGML_ASSERT(draft(adaptive, history, 40).size() == 2);
        common_ngram_map_accept(adaptive, 2);

        // Growing the index must preserve the rejected key's limit.
        history.resize(300, 30);
        GGML_ASSERT(draft(adaptive, history, 10) == llama_tokens{11});
        common_ngram_map_accept(adaptive, 1);
        GGML_ASSERT(draft(adaptive, history, 10).size() == 2);
        common_ngram_map_accept(adaptive, 2);
        GGML_ASSERT(draft(adaptive, history, 10).size() == 4);
        common_ngram_map_accept(adaptive, 1);
        GGML_ASSERT(draft(adaptive, history, 10).size() == 1);

        common_ngram_map_begin(adaptive, history);
        common_ngram_map_accept(adaptive, 0);
        GGML_ASSERT(draft(adaptive, history, 10).size() == 4);
    }

    // Keys with identical low hash bits must not share drafts.
    common_ngram_map keys(1, 1, true, 1);
    history = {1, 21, 65536, 22, 131075, 23, 196610, 24};
    common_ngram_map_begin(keys, history);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(draft(keys, history, 65536*i + (1 ^ i)) == llama_tokens{21 + i});
    }
    GGML_ASSERT(draft(keys, history, 262149).empty());
}
