#pragma once
//
// common/ngram-map.h: structures used to manage a map from n-grams to a list of m-grams
//
// These structures are used to do a lookup of n-grams followed by m-grams in token history.
//
// There are two algorithms implemented:
// 1. ngram_simple: lookup of n-grams followed by m-grams in token history.
// 2. ngram_map: lookup of n-grams followed by m-grams in token history using a map.
//    Only key-4-values mode stores the distribution of continuations.
//
// ref: https://github.com/ggml-org/llama.cpp/pull/18471
//

#include "llama.h"
#include "common.h"

#include <array>
#include <vector>

// n-gram simple
//

// config of n-gram simple.
struct common_ngram_simple_config {
    uint16_t   size_ngram;      // size of n-grams to lookup in self-mode
    uint16_t   size_mgram;      // size of m-grams to draft in self-mode
};

// Searches for a n-gram in the history and checks whether a draft sequence should be generated.
llama_tokens common_ngram_simple_draft(
        const common_ngram_simple_config & config,
        const llama_tokens & tokens, llama_token sampled);


// n-gram map
//

// Each slot refers to an n-gram or m-gram in the token history.
struct common_ngram_map_slot {
    uint32_t pos   = 0;
    uint16_t hits  = 0; // zero marks an empty slot
    uint16_t limit = 0;
};

// Keep each four-way lookup within one 64-byte cache line.
struct alignas(32) common_ngram_map_bucket {
    common_ngram_map_slot slots[4];
};

struct common_ngram_map {
    uint16_t size_key;
    uint16_t size_value;
    bool     key_only;
    uint16_t min_hits;

    common_ngram_map(uint16_t sz_key, uint16_t sz_value, bool only_keys, uint16_t min_hits)
        : size_key(sz_key), size_value(sz_value), key_only(only_keys), min_hits(min_hits), draft_limit(sz_value) {}

    std::vector<common_ngram_map_bucket> keys;
    std::vector<std::array<common_ngram_map_slot, 4>> values; // empty in key-only mode

    size_t prompt_size = 0;
    size_t history_size = 0;
    size_t next_key = 0; // first position without a complete continuation at the last lookup

    uint16_t draft_limit; // shared by keys in this sequence
    uint16_t last_size = 0;
    uint16_t poor_drafts = 0;
    size_t last_key = SIZE_MAX;
    size_t last_value = 0;
};

// Initialize the n-gram map with the given token history.
// map:                the ngram map to initialize.
// tokens:             the token history to base the map on.
void common_ngram_map_begin(
    common_ngram_map & map,
    const llama_tokens & tokens);

// Searches for the n-gram in the history and checks whether a draft sequence should be generated.
// map:                the ngram map to search in.
// inp:                the tokens generated so far.
// sampled:            the token that was just sampled.
// draft:              vector to store the draft tokens, initially empty.
// n_max:              verification budget for this step (nonpositive for no extra limit).
void common_ngram_map_draft(
    common_ngram_map & map,
    const llama_tokens & inp, llama_token sampled,
    llama_tokens & draft, int32_t n_max = -1);

// Update the statistics of a value after a draft was processed.
void common_ngram_map_accept(common_ngram_map & map, uint16_t n_accepted);
