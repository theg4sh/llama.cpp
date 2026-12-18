#include "ngram-map.h"

static llama_tokens draft(common_ngram_map & map, const llama_tokens & history, llama_token last = 2) {
    llama_tokens result;
    common_ngram_map_draft(map, history, last, result);
    return result;
}

int main() {
    const llama_tokens a = {3, 4};
    const llama_tokens b = {7, 8};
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

    // Keys with identical low hash bits must not share drafts.
    common_ngram_map keys(1, 1, true, 1);
    history = {1, 21, 65536, 22, 131075, 23, 196610, 24};
    common_ngram_map_begin(keys, history);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(draft(keys, history, 65536*i + (1 ^ i)) == llama_tokens{21 + i});
    }
    GGML_ASSERT(draft(keys, history, 262149).empty());
}
