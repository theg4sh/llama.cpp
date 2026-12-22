#include "common.h"
#include "hyperword.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <utility>

static common_speculative_ptr make_drafter(int32_t limit) {
    common_params_speculative params;
    params.types       = common_speculative_types_from_names({"hyperword"});
    params.draft.n_max = limit;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(spec && common_speculative_n_max(spec.get()) == common_speculative_n_max(&params));
    GGML_ASSERT(common_speculative_type_name_str(params.types) == "hyperword");
    return spec;
}

static llama_tokens propose(common_speculative * spec, const llama_tokens & prompt, llama_token last, int32_t limit = -1, llama_seq_id seq = 0) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, seq);
    dp.drafting = true;
    dp.n_max    = limit;
    dp.prompt   = &prompt;
    dp.id_last  = last;
    dp.result   = &result;
    common_speculative_draft(spec);
    GGML_ASSERT(!dp.drafting);
    dp = {};
    return result;
}

// Find sources by scanning the raw history, without the incremental occurrence index.
static llama_tokens reference(const llama_tokens & tokens, llama_token last, size_t cap, size_t budget) {
    llama_tokens query = tokens;
    query.push_back(last);
    std::vector<std::pair<size_t, size_t>> sources;
    for (size_t end = tokens.size(); end >= cap + 2 && sources.size() < 8; --end) {
        const size_t pos = end - cap;
        size_t score = 0;
        while (score < std::min<size_t>(pos, 32) && tokens[pos - 1 - score] == query[query.size() - 1 - score]) {
            ++score;
        }
        if (score >= 2) {
            sources.emplace_back(score, pos);
        }
    }

    llama_tokens result;
    if (sources.size() >= 2) {
        std::sort(sources.rbegin(), sources.rend());
        const auto a = tokens.begin() + sources[0].second;
        const auto b = tokens.begin() + sources[1].second;
        if (a + cap <= b || b + cap <= a) {
            return llama_tokens(a, std::mismatch(a, a + budget, b).first);
        }
    }
    common_hyperword_prompt::draft(tokens, last, int32_t(budget), result);
    return result;
}

static void test_consensus() {
    // The most recent pair follows 6. Both earlier pairs follow 9 and agree until the third ID.
    auto spec = make_drafter(3);
    llama_tokens tokens = {9, 1, 2, 7, 8, 3, 9, 1, 2, 7, 8, 4, 6, 1, 2, 0, 0, 0, 9, 1};
    GGML_ASSERT(propose(spec.get(), tokens, 2) == llama_tokens({7, 8}));
    GGML_ASSERT(propose(spec.get(), tokens, 2, 1) == llama_tokens{7});
    tokens[9] = 5;
    GGML_ASSERT(propose(spec.get(), tokens, 2).empty());
    tokens[9] = 7;
    tokens[11] = 3;
    GGML_ASSERT(propose(spec.get(), tokens, 2) == llama_tokens({7, 8, 3}));

    // The longer left match drops out when eight more recent sources are available.
    spec = make_drafter(1);
    tokens = {9, 1, 2, 7};
    for (int i = 0; i < 7; ++i) {
        tokens.insert(tokens.end(), {6, 1, 2, 3});
    }
    tokens.insert(tokens.end(), {9, 1});
    GGML_ASSERT(propose(spec.get(), tokens, 2).empty());
    tokens.insert(tokens.end(), {6, 1, 2, 3, 9, 1});
    GGML_ASSERT(propose(spec.get(), tokens, 2) == llama_tokens{3});
}

static void test_incremental() {
    std::mt19937 rng(173);
    for (int32_t history : {4, 7, 31, 64, 127, 512}) {
        common_hyperword_dictionary dict({history, false}, 16);
        llama_tokens prompt;
        const size_t stride = std::max(1, history / 8);
        for (int i = 0; i < 2048; ++i) {
            if (i % 103 == 102) {
                prompt.resize(prompt.size() - 13);
            }
            if (i % 47 == 46) {
                prompt[prompt.size() - 3] ^= 1;
            }
            prompt.insert(prompt.end(), 1 + rng() % 3, rng() % 5);
            const llama_token last = rng() % 5;
            const size_t excess = prompt.size() > size_t(history) ? prompt.size() - history : 0;
            const size_t start = (excess + stride - 1) / stride * stride;
            const llama_tokens suffix(prompt.begin() + start, prompt.end());
            if (i % 23 == 0) {
                GGML_ASSERT(dict.warmup(prompt) == suffix.size());
            }
            const int32_t budget = 1 + i % 16;
            llama_tokens actual;
            dict.draft(prompt, last, budget, actual);
            GGML_ASSERT(actual == reference(suffix, last, 16, budget));
        }
    }

    // The only matching phrase is older than the prompt codec's block size.
    llama_tokens history(128, 42);
    for (int i = 0; i < 640; ++i) {
        history.push_back(1000 + i);
    }
    history.push_back(42);
    common_hyperword_dictionary small({512, false}, 8);
    common_hyperword_dictionary large({4096, false}, 8);
    llama_tokens result;
    small.draft(history, 42, 8, result);
    GGML_ASSERT(result.empty());
    large.draft(history, 42, 8, result);
    GGML_ASSERT(result == llama_tokens(8, 42));
    result.clear();
    history[0] = LLAMA_TOKEN_NULL;
    large.draft(history, 42, 8, result);
    GGML_ASSERT(result.empty());
    std::fill_n(history.begin(), 128, 43);
    large.draft(history, 42, 8, result);
    GGML_ASSERT(result.empty());

    common_hyperword_dictionary max_size({32768, false}, 512);
    llama_tokens repeated(32768, INT32_MAX);
    max_size.draft(repeated, INT32_MAX, 512, result);
    GGML_ASSERT(!result.empty() && result.size() <= 512 && result == llama_tokens(result.size(), INT32_MAX));
    result.clear();
    for (int pos : {0, 16384, 32767}) {
        repeated[pos] = 1;
    }
    max_size.draft(repeated, INT32_MAX, 512, result);
    GGML_ASSERT(result == llama_tokens(512, INT32_MAX));
}

static void test_warmup() {
    common_hyperword_dictionary dict({4096, true}, 8);
    llama_tokens prompt(4096, 42);
    GGML_ASSERT(dict.warmup({}) == 0);
    GGML_ASSERT(dict.warmup(prompt) == 4096);
    prompt.push_back(42);
    GGML_ASSERT(dict.warmup(prompt) == 3585);
    llama_tokens result;
    dict.draft(prompt, 42, 8, result);
    GGML_ASSERT(result == llama_tokens(8, 42));

    // Warmup starts a new request. An outstanding rejection cannot suppress its first draft.
    dict.accept(0);
    prompt.push_back(42);
    GGML_ASSERT(dict.warmup(prompt) == 3586);
    result.clear();
    dict.draft(prompt, 42, 8, result);
    GGML_ASSERT(result == llama_tokens(8, 42));

    prompt.back() = LLAMA_TOKEN_NULL;
    GGML_ASSERT(dict.warmup(prompt) == 0);
    prompt.assign(128, 43);
    GGML_ASSERT(dict.warmup(prompt) == prompt.size());
    result.clear();
    dict.draft(prompt, 43, 8, result);
    GGML_ASSERT(result == llama_tokens(8, 43));
    common_hyperword_dictionary disabled({4096, true}, 0);
    GGML_ASSERT(disabled.warmup(prompt) == 0);
}

static void test_adaptive() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD };
    params.draft.n_max = 8;
    common_speculative_ptr spec(common_speculative_init(params, 2));
    llama_tokens prompt(128, 43);
    prompt.insert(prompt.end(), 128, 42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 8);

    // A replay includes the correction in the callback count. The first proposed ID missed.
    common_speculative_accept(spec.get(), 0, 1);
    prompt.insert(prompt.end(), {42, 77, 43});
    GGML_ASSERT(propose(spec.get(), prompt, 43).size() == 8);
    prompt.push_back(42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).empty());
    prompt.push_back(42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 4);
    GGML_ASSERT(propose(spec.get(), prompt, 42, -1, 1).size() == 8);
    common_speculative_accept(spec.get(), 0, 4);
    prompt.insert(prompt.end(), 5, 42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 5);
    common_speculative_accept(spec.get(), 0, 0);
    prompt.push_back(42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).empty());
    prompt.push_back(42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 2);
    common_speculative_begin(spec.get(), 0, prompt);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 8);
    common_speculative_accept(spec.get(), 0, 3);
    prompt.insert(prompt.end(), {42, 42, 42, 77, 42});
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 5);
    GGML_ASSERT(propose(spec.get(), prompt, 42, 1).size() == 1);

    params.hyperword.adaptive = false;
    spec.reset(common_speculative_init(params, 1));
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 8);
    common_speculative_accept(spec.get(), 0, 0);
    prompt.push_back(42);
    GGML_ASSERT(propose(spec.get(), prompt, 42).size() == 8);
}

static void test_hyperword_limits() {
    const llama_tokens prompt(64, 42);
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD };
    params.draft.n_max = 2;
    common_speculative_ptr inherited(common_speculative_init(params, 1));
    GGML_ASSERT(params.hyperword_n_max == -1 && params.hyperword_n_min == 1);
    GGML_ASSERT(common_speculative_n_max(&params) == 2 && common_speculative_n_max(inherited.get()) == 2);
    GGML_ASSERT(propose(inherited.get(), prompt, 42) == llama_tokens(2, 42));

    params.hyperword_n_max = 8;
    params.hyperword_n_min = 3;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(common_speculative_n_max(spec.get()) == 8);
    GGML_ASSERT(propose(spec.get(), prompt, 42) == llama_tokens(8, 42));
    GGML_ASSERT(propose(spec.get(), prompt, 42, 3) == llama_tokens(3, 42));
    GGML_ASSERT(propose(spec.get(), prompt, 42, 2).empty());
    GGML_ASSERT(propose(spec.get(), llama_tokens(5, 42), 42).empty());

    params.types = common_speculative_types_from_names({"draft-mtp"});
    GGML_ASSERT(params.need_n_rs_seq() == 2 && common_speculative_n_max(&params) == 2);
    params.types = common_speculative_types_from_names({"hyperword", "draft-mtp"});
    GGML_ASSERT(params.need_n_rs_seq() == 8 && common_speculative_n_max(&params) == 8);
    params.types = common_speculative_types_from_names({"draft-mtp", "hyperword"});
    GGML_ASSERT(params.need_n_rs_seq() == 10 && common_speculative_n_max(&params) == 10);
    params.hyperword_n_max = INT32_MAX;
    GGML_ASSERT(params.need_n_rs_seq() == 16 && common_speculative_n_max(&params) == 16);
    params.hyperword_n_max = -1;
    GGML_ASSERT(params.need_n_rs_seq() == 4 && common_speculative_n_max(&params) == 4);

    for (auto type : { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH }) {
        params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD, type };
        params.hyperword_n_max = 8;
        GGML_ASSERT(common_speculative_n_max(&params) == 8);
        params.hyperword_n_max = 0;
        GGML_ASSERT(common_speculative_n_max(&params) == 2);
    }
}

static void test_packing() {
    common_hyperword_prompt saved;
    std::mt19937 rng(173);
    for (int size : {0, 1, 2, 3, 511, 512, 513, 1024, 4097, 65537}) {
        for (int alphabet : {1, 2, 7, 64, 4096}) {
            llama_tokens tokens(size);
            for (auto & t : tokens) {
                t = rng() % alphabet;
            }
            saved.assign(tokens, true);
            GGML_ASSERT(saved.size() == tokens.size() && saved.words() <= tokens.size());
            if (size >= 511 && alphabet == 1) {
                GGML_ASSERT(saved.words() < tokens.size() / 4);
            }
            GGML_ASSERT(saved.expand() == tokens);
            GGML_ASSERT(saved.expand() == tokens);
            saved.assign(tokens, false);
            GGML_ASSERT(saved.words() == tokens.size() && saved.expand() == tokens);
        }
    }

    llama_tokens invalid(1024, 42);
    invalid.back() = LLAMA_TOKEN_NULL;
    saved.assign(invalid, true);
    GGML_ASSERT(saved.words() == invalid.size() && saved.expand() == invalid);
    saved.assign({INT32_MAX, 0, INT32_MAX, 0, INT32_MAX, 0}, true);
    GGML_ASSERT(saved.words() < saved.size());
    GGML_ASSERT(saved.expand() == llama_tokens({INT32_MAX, 0, INT32_MAX, 0, INT32_MAX, 0}));
    saved.clear();
    GGML_ASSERT(saved.size() == 0 && saved.expand().empty());
}

static void print_list(const llama_tokens & tokens) {
    printf("[");
    for (size_t i = 0; i < tokens.size(); ++i) {
        printf("%s%d", i ? ";" : "", tokens[i]);
    }
    printf("]");
}

static void test_sources(bool coq) {
    auto spec = make_drafter(4);
    llama_tokens key;
    for (int id = 100; id <= 115; ++id) {
        key.push_back(id);
    }
    const llama_tokens word = {400, 401, 402, 403};

    // The older example matches 16 IDs including the sample. Ties and a lead below four must abstain.
    for (const int runner : {0, 12, 13, 16}) {
        llama_tokens prompt = key;
        prompt.insert(prompt.end(), {400, 401, 402, 403, 999});
        llama_tokens positions = {16};
        if (runner) {
            prompt.insert(prompt.end(), key.end() - runner, key.end());
            positions.insert(positions.begin(), llama_token(prompt.size()));
            prompt.insert(prompt.end(), {41, 42, 43, 44, 998});
        }
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        common_speculative_begin(spec.get(), 0, prompt);
        const auto result = propose(spec.get(), prompt, key.back());
        GGML_ASSERT(result == (runner <= 12 ? word : llama_tokens{}));
        if (coq) {
            printf("Example source%d : Ranking.draft ", runner);
            print_list(prompt);
            printf(" 115 ");
            print_list(positions);
            printf(" %zu 4 4 [] = ", prompt.size());
            print_list(result);
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
        if (!runner) {
            GGML_ASSERT(propose(spec.get(), prompt, key.back(), 2) == llama_tokens({400, 401}));
            prompt[0] = 999;
            common_speculative_begin(spec.get(), 0, prompt);
            GGML_ASSERT(propose(spec.get(), prompt, key.back()).empty());
        }
    }

    // An aligned pattern supplies 1, 2. A source must agree with both before adding IDs.
    for (bool agrees : {false, true}) {
        llama_tokens prompt = key;
        prompt.insert(prompt.end(), {1, agrees ? 2 : 5, 402, 403, 999, 1, 2, 398, 4});
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        prompt.insert(prompt.end(), {209, 1, 2, 3, 4});
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        prompt.insert(prompt.end(), {299, 1, 2, 399, 4});
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        common_speculative_begin(spec.get(), 0, prompt);
        const auto result = propose(spec.get(), prompt, key.back());
        GGML_ASSERT(result == (agrees ? llama_tokens{1, 2, 402, 403} : llama_tokens{1, 2}));
        if (coq) {
            printf("Example prefix%d : Ranking.draft ", int(agrees));
            print_list(prompt);
            printf(" 115 [16] %zu 4 4 [1;2] = ", prompt.size());
            print_list(result);
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
    }
}

static void test_prompt_sources() {
    common_params_speculative_hyperword params;
    params.history = 64;
    const llama_tokens key = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const llama_tokens word = {71, 72, 73, 74};

    // Resetting after warmup must not promote the generated continuation to prompt text.
    {
        auto prompt = key;
        prompt.insert(prompt.end(), word.begin(), word.end());
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        common_hyperword_dictionary dict(params, 4);
        llama_tokens result;
        dict.draft(key, key.back(), 0, result);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result == word);
        result.clear();

        dict.warmup(key);
        dict.draft(key, key.back(), 0, result);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result.empty());
        dict.draft(prompt, LLAMA_TOKEN_NULL, 4, result);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result.empty());

        dict.warmup(prompt);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result == word);

        common_hyperword_dictionary invalid(params, 4);
        result.clear();
        GGML_ASSERT(invalid.warmup({LLAMA_TOKEN_NULL}) == 0);
        invalid.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result.empty());
    }

    // Adding the new suffix evicts the first 16 IDs in the padded case.
    for (int pad : {0, 40}) {
        llama_tokens prompt(pad, 90);
        prompt.insert(prompt.end(), key.begin(), key.end());
        prompt.insert(prompt.end(), word.begin(), word.end());
        common_hyperword_dictionary dict(params, 4);
        dict.warmup(llama_tokens(prompt.begin(), prompt.end() - 1));
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);
        llama_tokens result;
        dict.draft(prompt, key.back(), 2, result);
        GGML_ASSERT(result.empty());

        // The last source ID was generated. A new warmup makes the entire word eligible.
        dict.warmup(prompt);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result == word);
    }

    // Neither a rewind nor an edit to a retained ID starts a new warm prompt.
    for (int pad : {0, 40}) {
        llama_tokens prefix(pad, 90);
        prefix.insert(prefix.end(), key.begin(), key.end());
        prefix.insert(prefix.end(), word.begin(), word.end());
        auto prompt = prefix;
        prompt.insert(prompt.end(), key.begin(), key.end() - 1);

        common_hyperword_dictionary dict(params, 4);
        llama_tokens result;
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result == word);
        result.clear();

        auto longer = prompt;
        longer.push_back(90);
        dict.warmup(longer);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result.empty());

        prefix.back() = 90;
        dict.warmup(prefix);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result.empty());

        prefix.back() = word.back();
        dict.warmup(prefix);
        dict.draft(prompt, key.back(), 4, result);
        GGML_ASSERT(result == word);
    }

    // A window shift larger than UINT16_MAX must remove all earlier prompt IDs.
    common_hyperword_dictionary dict(params, 4);
    llama_tokens prompt(64, 90);
    dict.warmup(prompt);
    prompt.resize(65536 + 29, 90);
    prompt.insert(prompt.end(), key.begin(), key.end());
    prompt.insert(prompt.end(), word.begin(), word.end());
    prompt.insert(prompt.end(), key.begin(), key.end() - 1);
    llama_tokens result;
    dict.draft(prompt, key.back(), 4, result);
    GGML_ASSERT(result.empty());
}

static void test_source_feedback() {
    common_hyperword_dictionary dict({512, true}, 4);
    llama_tokens prompt;
    auto key = [&](int id) {
        for (int j = 0; j < 14; ++j) {
            prompt.push_back(100*id + 10 + j);
        }
        prompt.push_back(1);
    };
    for (int id = 0; id < 3; ++id) {
        key(id);
        prompt.insert(prompt.end(), {2, 500 + id, 601, 602, 603});
    }

    llama_tokens result;
    key(0);
    dict.warmup(prompt);
    dict.draft(prompt, 2, 4, result);
    GGML_ASSERT(result == llama_tokens({500, 601, 602, 603}));

    // A correction can count as one accepted token. Skip once and halve the limit for the shared pair.
    dict.accept(1);
    prompt.insert(prompt.end(), {2, 999});
    key(1);
    result.clear();
    dict.draft(prompt, 2, 4, result);
    GGML_ASSERT(result.empty());
    prompt.insert(prompt.end(), {2, 998});
    key(2);
    dict.draft(prompt, 2, 4, result);
    GGML_ASSERT(result == llama_tokens({502, 601}));
}

static void test_edits(bool coq) {
    auto spec = make_drafter(4);
    const llama_tokens word = {71, 72, 73, 74};
    const llama_tokens before = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (int a : {1, 3, 4}) {
        for (int b : {1, 3, 4}) {
            llama_tokens prompt = before;
            prompt.insert(prompt.end(), a, 55);
            prompt.insert(prompt.end(), {61, 62, 63, 64});
            const int pos = int(prompt.size());
            prompt.insert(prompt.end(), word.begin(), word.end());
            prompt.insert(prompt.end(), {91, 92});
            prompt.insert(prompt.end(), before.begin(), before.end());
            prompt.insert(prompt.end(), b, 56);
            prompt.insert(prompt.end(), {61, 62, 63});
            common_speculative_begin(spec.get(), 0, prompt);
            const auto result = propose(spec.get(), prompt, 64);
            GGML_ASSERT(result == (a <= 3 && b <= 3 ? word : llama_tokens{}));
            if (coq) {
                printf("Example edit%d%d : Ranking.draft ", a, b);
                print_list(prompt);
                printf(" 64 [%d] %zu 4 4 [] = ", pos, prompt.size());
                print_list(result);
                printf(". Proof. vm_compute. reflexivity. Qed.\n");
            }
            if (!result.empty()) {
                GGML_ASSERT(propose(spec.get(), prompt, 64, 2) == llama_tokens({71, 72}));
                prompt[0] = 900;
                common_speculative_begin(spec.get(), 0, prompt);
                GGML_ASSERT(propose(spec.get(), prompt, 64).empty());
            }
        }
    }
}

static void test_fields(bool coq) {
    auto spec = make_drafter(3);
    llama_tokens history;
    for (int id = 90; id <= 93; ++id) {
        history.insert(history.end(), {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, id, id, 13, id, 17, 18});
    }
    history.resize(history.size() - 5);
    // Both earlier fields supplied the same value. A conflict now stops the draft at the literal.
    for (int last : {93, 94}) {
        const auto result = propose(spec.get(), history, last);
        GGML_ASSERT(result == (last == 93 ? llama_tokens{13, 93, 17} : llama_tokens{13}));
        if (coq) {
            printf("Example field%d : Fields.extend 3 [] (13 :: match Fields.resolve [93;%d] with Some x => [x;17] | None => [] end) = ", last, last);
            print_list(result);
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
    }
    history.back() = 94;
    GGML_ASSERT(propose(spec.get(), history, 94, 2) == llama_tokens({13, 94}));
    history.resize(history.size() - 2);
    GGML_ASSERT(propose(spec.get(), history, 33).empty());

    // At period 128 the shortest supporting history has 287 committed IDs and the sample.
    history.clear();
    for (int i = 0; i < 287; ++i) {
        history.push_back(i % 128);
    }
    history[31] = 1001;
    history[159] = 1002;
    spec = make_drafter(512);
    GGML_ASSERT(propose(spec.get(), history, 1003) == llama_tokens(history.end() - 127, history.end()));
    history.erase(history.begin());
    GGML_ASSERT(propose(spec.get(), history, 1003).empty());
}

static void test_field_feedback() {
    common_hyperword_dictionary dict({4096, true}, 4);
    llama_tokens prompt, result;
    auto append = [&](int start) {
        for (int id = start; id < start + 4; ++id) {
            prompt.insert(prompt.end(), {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, id, 44, 45, 46, id, 47, 48, 49});
        }
        prompt.resize(prompt.size() - 6);
    };
    append(90);
    dict.draft(prompt, 45, 4, result);
    GGML_ASSERT(result == llama_tokens({46, 93, 47, 48}));
    // The correction counts in the callback. Only the literal and the substituted field matched.
    dict.accept(3);
    prompt.insert(prompt.end(), {45, 46, 93, 88, 48, 49});
    append(94);
    result.clear();
    dict.draft(prompt, 45, 4, result);
    GGML_ASSERT(result == llama_tokens({46, 97, 47}));
}

// Emit checkable equations instead of trusting a second C++ implementation.
static void test_prompts(common_speculative * spec, bool coq) {
    if (coq) {
        printf("From Coq Require Import List. Import ListNotations. Require Import Hyperword.\n");
    }
    int cases = 0;
    int hits  = 0;
    for (int n = 1; n <= 9; ++n) {
        for (int bits = 0; bits < (1 << n); ++bits) {
            llama_tokens prompt;
            for (int i = 0; i < n; ++i) {
                prompt.push_back((bits >> i) & 1);
            }
            common_hyperword_prompt saved;
            saved.assign(prompt, true);
            GGML_ASSERT(saved.expand() == prompt);
            for (llama_token last : {0, 1}) {
                const auto result = propose(spec, prompt, last);
                if (!result.empty()) {
                    llama_tokens witness = {prompt.back(), last};
                    witness.insert(witness.end(), result.begin(), result.end());
                    GGML_ASSERT(std::search(prompt.begin(), prompt.end(), witness.begin(), witness.end()) != prompt.end());
                    ++hits;
                }
                if (coq) {
                    printf("Example run%d : draft [%d;%d] ", cases, last, prompt.back());
                    print_list(prompt);
                    printf(" 8 = ");
                    print_list(result);
                    printf(". Proof. vm_compute. reflexivity. Qed.\n");
                }
                ++cases;
            }
        }
    }
    GGML_ASSERT(hits > 0 && hits < cases);
    if (coq) {
        // Exercise clipped and nested joins beyond the exhaustive small domain.
        for (int limit : {0, 1, 3, 8}) {
            const llama_tokens repeated(32, 2);
            llama_tokens joined;
            common_hyperword_prompt::draft(repeated, 2, limit, joined);
            printf("Example clip%d : draft [2;2] ", limit);
            print_list(repeated);
            printf(" %d = ", limit);
            print_list(joined);
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
            printf("Example extend%d : Fields.extend %d ", limit, limit);
            print_list(joined);
            printf(" (repeat 2 %d) = ", limit);
            print_list(propose(spec, repeated, 2, limit));
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
        const llama_tokens a = {3, 4, 5, 6, 7, 8, 9, 10};
        for (size_t shared = 0; shared <= a.size(); ++shared) {
            llama_tokens b = a;
            if (shared < b.size()) {
                b[shared] = 11;
            }
            llama_tokens prompt = {1, 2};
            prompt.insert(prompt.end(), a.begin(), a.end());
            prompt.insert(prompt.end(), {1, 2});
            prompt.insert(prompt.end(), b.begin(), b.end());
            prompt.push_back(1);
            printf("Example agree%zu : Consensus.agree 8 ", shared);
            print_list(a);
            printf(" ");
            print_list(b);
            printf(" = ");
            print_list(propose(spec, prompt, 2));
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
    }
    fprintf(stderr, "%d drafts over %d binary cases\n", hits, cases);
}

static void test_corpus() {
    common_hyperword_corpus corpus;
    auto draft = [&](const llama_tokens & prompt, llama_token last, int32_t budget = 8) {
        llama_tokens result;
        result.reserve(512);
        corpus.draft(prompt, last, budget, result);
        return result;
    };

    corpus.build();
    GGML_ASSERT(corpus.empty() && draft({1, 2}, 3).empty());
    corpus.add_document({});
    corpus.add_document({1, 2, LLAMA_TOKEN_NULL, 3, 4});
    GGML_ASSERT(corpus.empty());
    corpus.add_document({1, 2});
    corpus.add_document({3, 4, 5});
    corpus.build();
    GGML_ASSERT(corpus.entries3() == 0 && corpus.entries4() == 0);
    GGML_ASSERT(draft({1, 2, 3}, 4).empty());

    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5, 6, 7});
    corpus.add_document({8, 9, 10, 11});
    corpus.build();
    GGML_ASSERT(corpus.size() == 11 && corpus.documents() == 2);
    GGML_ASSERT(corpus.entries4() == 3 && corpus.entries3() == 0);
    GGML_ASSERT(draft({2, 3}, 4).empty()); // singleton triple
    GGML_ASSERT(draft({0, 1, 2, 3}, 4) == llama_tokens({5, 6, 7}));
    GGML_ASSERT(draft({1, 2, 3}, 4, 2) == llama_tokens({5, 6}));
    GGML_ASSERT(draft({1, 2, 3}, 4, 0).empty() && draft({1, 2, 3}, 4, -1).empty());
    GGML_ASSERT(draft({3, 4, 5}, 6, INT32_MAX) == llama_tokens{7});
    GGML_ASSERT(draft({4, 5, 6}, 7).empty() && draft({5, 6, 7}, 8).empty());
    GGML_ASSERT(draft({}, 3).empty() && draft({2}, 3).empty());
    GGML_ASSERT(draft({1, 2, -1}, 4).empty() && draft({1, -1, 3}, 4).empty() && draft({1, 2, 3}, -1).empty());

    // Both contexts become ambiguous at the third prediction.
    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5, 6, 7, 8});
    corpus.add_document({9, 2, 3, 4, 5, 6, 8, 7});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4) == llama_tokens({5, 6}));
    GGML_ASSERT(draft({2, 3}, 4) == llama_tokens({5, 6})); // start with a repeated triple
    GGML_ASSERT(draft({3, 4, 5}, 6).empty());
    GGML_ASSERT(draft({3}, 4).empty()); // even a deterministic pair is insufficient

    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5});
    corpus.add_document({1, 2, 3, 4, 6});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4).empty());
    corpus.add_document({1, 2, 3, 4, 5});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4) == llama_tokens{5}); // 2/3 qualifies only for the quad
    GGML_ASSERT(draft({2, 3}, 4).empty());
    corpus.add_document({7, 2, 3, 4, 5});
    corpus.build();
    GGML_ASSERT(draft({9, 2, 3}, 4) == llama_tokens{5}); // exactly 3/4
    corpus.add_document({8, 2, 3, 4, 6});
    for (int i = 0; i < 3; ++i) {
        corpus.add_document({7, 2, 3, 4, 5});
    }
    corpus.build();
    GGML_ASSERT(draft({2, 3}, 4) == llama_tokens{5});
    GGML_ASSERT(draft({8, 2, 3}, 4) == llama_tokens{6}); // quad overrides triple
    GGML_ASSERT(draft({10, 11, 12}, 13).empty());

    common_hyperword_corpus moved(std::move(corpus));
    GGML_ASSERT(corpus.empty() && corpus.size() == 0 && corpus.documents() == 0);
    GGML_ASSERT(corpus.entries3() == 0 && corpus.entries4() == 0 && draft({8, 2, 3}, 4).empty());
    corpus = std::move(moved);
    GGML_ASSERT(moved.empty() && !moved.entries3() && !moved.entries4());
    GGML_ASSERT(draft({8, 2, 3}, 4) == llama_tokens{6});

    // A common pair with a deterministic successor and singleton triples is still noise.
    corpus.clear();
    for (int i = 10; i < 110; ++i) {
        corpus.add_document({i, 1, 2, 3});
    }
    corpus.build();
    for (int i = 10; i < 110; ++i) {
        GGML_ASSERT(draft({999, i, 1}, 2).empty());
    }

    corpus.clear();
    corpus.add_document(llama_tokens(6, 0));
    corpus.build();
    GGML_ASSERT(draft({0, 0, 0}, 0, 512) == llama_tokens(512, 0));

    corpus.clear();
    llama_tokens large(50000);
    for (size_t i = 0; i < large.size(); ++i) {
        large[i] = INT32_MAX - int32_t(i);
    }
    corpus.add_document(large);
    corpus.build();
    GGML_ASSERT(corpus.entries4() == large.size() - 4 && corpus.entries3() == 0);
    for (size_t i = 4; i < large.size(); i += 97) {
        GGML_ASSERT(draft({large[i-4], large[i-3], large[i-2]}, large[i-1], 1) == llama_tokens{large[i]});
    }
    GGML_ASSERT(draft({large[0], large[1], large[2]}, large[3], 512) == llama_tokens(large.begin() + 4, large.begin() + 516));
}

// Independent reference: count successors directly in each document, without hashing or sentinels.
static llama_tokens reference_draft(const std::vector<llama_tokens> & docs, llama_tokens history, int budget) {
    const size_t start = history.size();
    for (int step = 0; step < budget; ++step) {
        llama_token next = LLAMA_TOKEN_NULL;
        for (size_t n : {4, 3}) {
            if (history.size() < n) {
                continue;
            }
            std::map<llama_token, int> counts;
            int total = 0, best = 0;
            llama_token candidate = LLAMA_TOKEN_NULL;
            for (const auto & doc : docs) {
                for (size_t i = n; i < doc.size(); ++i) {
                    if (std::equal(history.end() - n, history.end(), doc.begin() + (i - n))) {
                        ++total;
                        if (++counts[doc[i]] > best) {
                            best = counts[doc[i]];
                            candidate = doc[i];
                        }
                    }
                }
            }
            if (total && (n == 4 ? 3*best >= 2*total : best >= 2 && 4*best >= 3*total)) {
                next = candidate;
                break;
            }
        }
        if (next < 0) {
            break;
        }
        history.push_back(next);
    }
    return llama_tokens(history.begin() + start, history.end());
}

static void test_corpus_random() {
    std::mt19937 rng(173);
    for (int trial = 0; trial < 100; ++trial) {
        common_hyperword_corpus corpus;
        std::vector<llama_tokens> docs(1 + rng()%8);
        const int alphabet = 2 + rng()%5;
        for (auto & doc : docs) {
            doc.resize(rng()%24);
            for (auto & t : doc) {
                t = rng()%alphabet;
            }
            corpus.add_document(doc);
        }
        corpus.build();
        for (int q = 0; q < 100; ++q) {
            llama_tokens prompt(1 + rng()%5);
            for (auto & t : prompt) {
                t = rng()%alphabet;
            }
            const auto last = llama_token(rng()%alphabet);
            const int budget = rng()%17;
            llama_tokens result;
            result.reserve(budget);
            corpus.draft(prompt, last, budget, result);
            prompt.push_back(last);
            GGML_ASSERT(result == reference_draft(docs, prompt, budget));
        }
    }
}

static void test_cache() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("test-hyperword-cache-" + std::to_string(std::random_device{}()));
    GGML_ASSERT(fs::create_directory(dir));
    const auto path = (dir / "index.bin").string();
    constexpr uint64_t hash = 0x0123456789abcdefULL;
    common_hyperword_corpus corpus, loaded;
    GGML_ASSERT(corpus.save_to_file(path, hash));
    GGML_ASSERT(loaded.load_from_file(path, hash) && loaded.empty());

    for (int i = 0; i < 32; ++i) {
        corpus.add_document({i, 40, 41, 42, 43, 44, i, 45});
    }
    corpus.build();
    GGML_ASSERT(corpus.save_to_file(path, hash));
    GGML_ASSERT(loaded.load_from_file(path, hash));
    GGML_ASSERT(loaded.size() == corpus.size() && loaded.documents() == corpus.documents());
    GGML_ASSERT(loaded.entries3() == corpus.entries3() && loaded.entries4() == corpus.entries4());
    GGML_ASSERT(loaded.entries3() && loaded.entries4());

    std::mt19937 rng(173);
    int hits = 0;
    for (int i = 0; i < 1000; ++i) {
        const llama_token id = rng()%32;
        const llama_tokens doc = {id, 40, 41, 42, 43, 44, id, 45};
        const size_t end = 2 + rng()%6;
        const size_t width = std::min<size_t>(end, 2 + rng()%3);
        llama_tokens prompt(doc.begin() + (end - width), doc.begin() + end);
        const int budget = rng()%9;
        llama_tokens expected, actual;
        corpus.draft(prompt, doc[end], budget, expected);
        loaded.draft(prompt, doc[end], budget, actual);
        GGML_ASSERT(actual == expected);
        hits += !actual.empty();
    }
    GGML_ASSERT(hits > 0 && hits < 1000);
    GGML_ASSERT(!loaded.load_from_file(path, hash + 1));
    GGML_ASSERT(!loaded.load_from_file(path, hash, 45)); // id 45 is outside this vocabulary
    GGML_ASSERT(!corpus.save_to_file(dir.string(), hash));

    std::ifstream in(path, std::ios::binary);
    const std::string good((std::istreambuf_iterator<char>(in)), {});
    in.close();
    constexpr size_t header = 80;
    GGML_ASSERT(good.size() > header && good.compare(0, 8, "LLHWIDX1") == 0);
    auto put = [](std::string & bytes, size_t offset, uint64_t value, size_t n = 8) {
        for (size_t j = 0; j < n; ++j) {
            bytes.at(offset + j) = char(value >> (8*j));
        }
    };
    auto reject = [&](std::string bytes, bool repair_checksum = false) {
        if (repair_checksum) {
            uint64_t checksum = 14695981039346656037ULL;
            for (size_t j = header; j < bytes.size(); ++j) {
                checksum = (checksum ^ uint8_t(bytes[j])) * 1099511628211ULL;
            }
            put(bytes, 72, checksum);
        }
        fs_write_atomic(path, bytes);
        GGML_ASSERT(!loaded.load_from_file(path, hash));
        llama_tokens result;
        loaded.draft({1, 40, 41}, 42, 8, result);
        GGML_ASSERT(result == llama_tokens({43, 44})); // failed loads leave the previous corpus intact
    };
    reject(good.substr(0, header - 1));
    reject(good.substr(0, good.size() - 1));
    reject(good + "x");
    for (size_t offset : {size_t(0), size_t(8), size_t(12), size_t(24), size_t(48), header}) {
        auto bad = good;
        bad[offset] ^= 1;
        reject(bad);
    }
    for (size_t offset : {32, 40, 48, 56, 64}) {
        auto bad = good;
        put(bad, offset, UINT64_MAX);
        reject(bad);
    }

    const size_t n_tokens = corpus.size() + corpus.documents() - 1;
    const size_t quads = header + 4*n_tokens;
    size_t slot = quads;
    while (good.compare(slot, 4, "\0\0\0\0", 4) == 0) {
        slot += 4;
    }
    for (uint32_t pos : {1u, uint32_t(n_tokens), 8u, 9u}) { // underflow, overflow, separator, key across separator
        auto bad = good;
        put(bad, slot, pos, 4);
        reject(bad, true);
    }
    auto bad = good;
    put(bad, header + 4*4, uint32_t(-2), 4); // negative successor of [0,40,41,42]
    reject(bad, true);
    bad = good;
    put(bad, 40, uint8_t(good[40]) + 1); // non-power-of-two slot count with matching file length
    bad.insert(quads, 4, '\0');
    reject(bad, true);
    fs::remove_all(dir);
}

static void test_warmup(llama_context * ctx) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("test-hyperword-" + std::to_string(std::random_device{}()));
    GGML_ASSERT(fs::create_directory(dir));
    GGML_ASSERT(fs::create_directory(dir / "src"));
    GGML_ASSERT(fs::create_directory(dir / "build"));
    // The test vocabulary hashes five bytes per token. First four tokens are identical.
    const std::string source = "aaaaaaaaaaaaaaaaaaaabbbbbcccccddddd";
    const auto tokens = common_tokenize(ctx, source, false, false);
    GGML_ASSERT(tokens.size() == 7 && tokens[0] != tokens[4]);
    const auto file = dir / "src" / "example.cpp";
    std::ofstream(file) << source;
    std::ofstream(dir / "build" / "ignored.cpp") << std::string(100, 'a');
    std::ofstream(dir / "binary", std::ios::binary) << std::string(100, 'a') << '\0';

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD };
    params.draft.ctx_tgt = ctx;
    params.draft.n_max = 64;
    const llama_token a = tokens[0];
    const auto before = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    for (const auto & path : {file, dir}) {
        params.hyperword_corpus = path.string();
        common_speculative_ptr warm(common_speculative_init(params, 1));
        GGML_ASSERT(warm && common_speculative_n_max(warm.get()) == 64);
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a) == llama_tokens(tokens.begin() + 4, tokens.end()));
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a, 1) == llama_tokens{tokens[4]});
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a, 0).empty());
        GGML_ASSERT(propose(warm.get(), {a, a, a}, INT32_MAX).empty());
        GGML_ASSERT(propose(warm.get(), llama_tokens(32, a), a, 4) == llama_tokens(4, a));
        GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == before);
    }
    params.hyperword_cache = (dir / ".index").string();
    params.hyperword_corpus = file.string();
    common_speculative_ptr built(common_speculative_init(params, 1));
    GGML_ASSERT(built && fs::is_regular_file(params.hyperword_cache));
    const auto expected = propose(built.get(), {a, a, a}, a);
    GGML_ASSERT(expected == llama_tokens(tokens.begin() + 4, tokens.end()));
    params.hyperword_corpus.clear();
    common_speculative_ptr cached(common_speculative_init(params, 1));
    GGML_ASSERT(cached && propose(cached.get(), {a, a, a}, a) == expected);
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == before);

    params.hyperword_corpus = file.string();
    fs_write_atomic(params.hyperword_cache, "truncated");
    common_speculative_ptr rebuilt(common_speculative_init(params, 1));
    GGML_ASSERT(rebuilt && propose(rebuilt.get(), {a, a, a}, a) == expected);
    GGML_ASSERT(fs::file_size(params.hyperword_cache) > 80);
    params.hyperword_cache.clear();

    params.hyperword_n_min = 3;
    common_speculative_ptr gated(common_speculative_init(params, 1));
    GGML_ASSERT(propose(gated.get(), {a, a, a}, a, 2).empty());
    GGML_ASSERT(propose(gated.get(), {a, a, a}, a, 3) == llama_tokens(tokens.begin() + 4, tokens.end()));

    // A two-token live draft yields to the corpus. Accepting the corpus must not penalize the live pair.
    llama_tokens history(5, a);
    common_speculative_begin(gated.get(), 0, history);
    GGML_ASSERT(propose(gated.get(), history, a) == expected);
    common_speculative_accept(gated.get(), 0, 3);
    history.push_back(a);
    history.insert(history.end(), expected.begin(), expected.end());
    history.insert(history.end(), 64, a);
    GGML_ASSERT(propose(gated.get(), history, a, 8) == llama_tokens(8, a));

    params.hyperword_n_min = 0;
    common_speculative_ptr ungated(common_speculative_init(params, 1));
    GGML_ASSERT(propose(ungated.get(), {a, a, a}, a) == expected);
    params.hyperword_n_min = 1;

    // Oversized text contributes its prefix. Binary files consume the separate scan budget.
    std::ofstream(file, std::ios::binary) << source << std::string(5*1024*1024, 'x');
    params.hyperword_corpus = file.string();
    common_speculative_ptr prefix(common_speculative_init(params, 1));
    GGML_ASSERT(propose(prefix.get(), {a, a, a}, a, 1) == llama_tokens{tokens[4]});
    for (int i = 0; i < 4; ++i) {
        std::ofstream binary(dir / std::to_string(i), std::ios::binary);
        binary.seekp(4*1024*1024 - 1);
        binary.put('\0');
        GGML_ASSERT(binary.good());
    }
    params.hyperword_corpus = dir.string();
    common_speculative_ptr limited(common_speculative_init(params, 1));
    GGML_ASSERT(limited && propose(limited.get(), {a, a, a}, a).empty());
    GGML_ASSERT(propose(limited.get(), llama_tokens(32, a), a, 4) == llama_tokens(4, a));
    fs::remove_all(dir);
}

static void test_mtp_tail(const char * path) {
    // Reuse the test vocabulary with a small MTP head. Zero weights give repeatable greedy drafts.
    gguf_context_ptr fixture(gguf_init_from_file(path, {true, nullptr}));
    GGML_ASSERT(fixture);
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_kv(meta.get(), fixture.get());
    gguf_set_val_str(meta.get(), "general.architecture", "qwen35");
    gguf_set_val_u32(meta.get(), "qwen35.context_length", 256);
    gguf_set_val_u32(meta.get(), "qwen35.embedding_length", 256);
    gguf_set_val_u32(meta.get(), "qwen35.feed_forward_length", 384);
    gguf_set_val_u32(meta.get(), "qwen35.block_count", 3);
    gguf_set_val_u32(meta.get(), "qwen35.nextn_predict_layers", 1);
    gguf_set_val_u32(meta.get(), "qwen35.attention.head_count", 2);
    gguf_set_val_f32(meta.get(), "qwen35.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "qwen35.ssm.conv_kernel", 4);
    gguf_set_val_u32(meta.get(), "qwen35.ssm.inner_size", 256);
    gguf_set_val_u32(meta.get(), "qwen35.ssm.state_size", 128);
    gguf_set_val_u32(meta.get(), "qwen35.ssm.time_step_rank", 2);
    gguf_set_val_u32(meta.get(), "qwen35.ssm.group_count", 2);
    gguf_set_val_u32(meta.get(), "qwen35.full_attention_interval", 2);
    const uint32_t sections[] = {8, 12, 12, 0};
    gguf_set_arr_data(meta.get(), "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), [](ggml_tensor * t, void *) {
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }, nullptr, mp));
    GGML_ASSERT(model);

    common_params_speculative params;
    params.types = common_speculative_types_from_names({"draft-mtp", "hyperword"});
    params.draft.n_max = 2;
    params.draft.p_min = 0.0f;
    params.draft.backend_sampling = false;
    params.hyperword_n_min = 3;
    params.hyperword_n_max = 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_seq_max = 2;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.n_rs_seq = params.need_n_rs_seq();
    llama_context_ptr tgt(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(tgt && llama_n_rs_seq(tgt.get()) == 6);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = 0;
    llama_context_ptr dft(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(dft);
    params.draft.ctx_tgt = tgt.get();
    params.draft.ctx_dft = dft.get();
    common_speculative_ptr spec(common_speculative_init(params, 2));
    GGML_ASSERT(spec && common_speculative_n_max(spec.get()) == 6);
    const auto prefix = propose(spec.get(), {11, 12, 13}, 14);
    GGML_ASSERT(prefix.size() == 2 && prefix[0] == prefix[1]);
    const llama_token t = prefix.front();
    const llama_tokens repeated(64, t);
    auto run = [&](int32_t budget) {
        llama_memory_clear(llama_get_memory(dft.get()), true);
        return propose(spec.get(), repeated, t, budget);
    };
    GGML_ASSERT(run(-1) == llama_tokens(6, t));
    GGML_ASSERT(run(5) == llama_tokens(5, t));
    GGML_ASSERT(run(4) == prefix); // room for only two tail tokens
    GGML_ASSERT(run(1) == llama_tokens{t});
    GGML_ASSERT(run(0).empty());

    // A repeated pair without the full four-token context cannot extend the prefix.
    llama_memory_clear(llama_get_memory(dft.get()), true);
    GGML_ASSERT(propose(spec.get(), repeated, t ^ 1) == prefix);

    llama_memory_clear(llama_get_memory(dft.get()), true);
    llama_tokens results[2];
    for (int id = 0; id < 2; ++id) {
        auto & dp = common_speculative_get_draft_params(spec.get(), id);
        dp.drafting = true;
        dp.prompt = &repeated;
        dp.id_last = t;
        dp.n_max = id == 0 ? 4 : 6;
        dp.result = &results[id];
    }
    common_speculative_draft(spec.get());
    GGML_ASSERT(results[0] == prefix && results[1] == llama_tokens(6, t));
    spec.reset();

    params.draft.n_min = 3;
    spec.reset(common_speculative_init(params, 2));
    GGML_ASSERT(run(-1).empty()); // no prefix, even with an exact live match
    spec.reset();
    params.draft.n_min = 0;

    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    spec.reset(common_speculative_init(params, 2));
    GGML_ASSERT(common_speculative_n_max(spec.get()) == 4 && run(-1) == llama_tokens(4, t));
    spec.reset();
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    spec.reset(common_speculative_init(params, 2));
    GGML_ASSERT(common_speculative_n_max(spec.get()) == 2 && run(-1) == prefix);
    spec.reset();

    // Find a five-byte chunk that encodes the MTP token in the fixture vocabulary.
    std::string piece;
    for (int i = 10000; i < 20000; ++i) {
        piece = std::to_string(i);
        if (common_tokenize(tgt.get(), piece, false) == llama_tokens{t}) {
            break;
        }
    }
    const std::string text = "aaaaabbbbb" + piece + piece + "cccccdddddeeeee";
    const auto tokens = common_tokenize(tgt.get(), text, false);
    GGML_ASSERT(tokens.size() == 7 && tokens[2] == t && tokens[3] == t);
    const auto file = std::filesystem::temp_directory_path() / ("test-mtp-tail-" + std::to_string(std::random_device{}()));
    std::ofstream(file, std::ios::binary) << text;
    params.types.push_back(COMMON_SPECULATIVE_TYPE_HYPERWORD);
    params.hyperword_corpus = file.string();
    params.draft.probabilistic = true;
    spec.reset(common_speculative_init(params, 2));
    std::filesystem::remove(file);

    llama_memory_clear(llama_get_memory(dft.get()), true);
    const llama_tokens prompt = {tokens[0]};
    const llama_tokens expected(tokens.begin() + 2, tokens.end());
    GGML_ASSERT(propose(spec.get(), prompt, tokens[1]) == expected);
    llama_memory_clear(llama_get_memory(dft.get()), true);
    GGML_ASSERT(propose(spec.get(), prompt, tokens[1] ^ 1) == prefix);

    llama_memory_clear(llama_get_memory(dft.get()), true);
    std::vector<std::vector<llama_token_data>> q;
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.prompt = &repeated;
    dp.id_last = t;
    dp.result = &result;
    dp.result_q = &q;
    dp.temp = 0.0f;
    common_speculative_draft(spec.get());
    GGML_ASSERT(result == llama_tokens(6, t) && q.size() == result.size());
    for (size_t i = prefix.size(); i < q.size(); ++i) {
        GGML_ASSERT(q[i].size() == 1 && q[i][0].id == t && q[i][0].p == 1.0f);
    }

    // Reject the whole proposal after the sampled token, using only recurrent replay.
    llama_memory_clear(llama_get_memory(dft.get()), true);
    common_batch verify(tgt.get());
    verify.add(t, 0, 0, true);
    for (auto id : result) {
        verify.add(id, verify.size(), 0, true);
    }
    GGML_ASSERT(llama_process(tgt.get(), LLAMA_PROCESS_TYPE_DECODE, verify.get()) == 0);
    GGML_ASSERT(common_speculative_process(spec.get(), verify));
    common_speculative_accept(spec.get(), 0, 0);
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(tgt.get()), 0, 1, -1));
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(tgt.get()), 0) == 0);
    common_batch retry(tgt.get());
    retry.add(t ^ 1, 1, 0, true);
    GGML_ASSERT(llama_process(tgt.get(), LLAMA_PROCESS_TYPE_DECODE, retry.get()) == 0);
}

static void test_target(common_speculative * spec, const char * path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    test_warmup(ctx.get());

    // Force full, partial and zero matches on the tiny random fixture.
    common_hyperword_prompt saved;
    saved.assign(llama_tokens(32, 42), true);
    GGML_ASSERT(saved.words() < saved.size());
    const auto & prompt = saved.expand();
    const auto word = propose(spec, prompt, 42);
    GGML_ASSERT(word.size() >= 4 && word == llama_tokens(word.size(), 42));
    for (size_t accept : {word.size(), size_t(1), size_t(0)}) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        auto draft = word;
        if (accept < draft.size()) {
            draft[accept] = 43;
        }
        common_batch batch(ctx.get());
        for (llama_token t : prompt) {
            batch.add(t, batch.size(), 0, false);
        }
        std::vector<int> idxs;
        idxs.push_back(batch.add(42, batch.size(), 0, true));
        for (llama_token t : draft) {
            idxs.push_back(batch.add(t, batch.size(), 0, true));
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        common_params_sampling params;
        params.temp = 0;
        params.logit_bias = {{42, 10000.0f}};
        common_sampler_ptr sampler(common_sampler_init(model.get(), params));
        const auto actual = common_sampler_sample_and_accept_n(sampler.get(), ctx.get(), idxs, draft);
        GGML_ASSERT(actual == llama_tokens(accept + 1, 42));
        common_speculative_accept(spec, 0, static_cast<uint16_t>(actual.size() - 1));
    }

    // Exercise real neural fallback with the CPU fixture. Five repeated tokens yield a two-token live match.
    llama_context_ptr dft(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(dft);
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    params.draft.ctx_tgt = ctx.get();
    params.draft.ctx_dft = dft.get();
    params.draft.p_min = 0.0f;
    params.hyperword_n_max = 8;
    params.hyperword_n_min = 3;
    for (int limit : {0, 2}) {
        params.draft.n_max = limit;
        common_speculative_ptr chain(common_speculative_init(params, 1));
        GGML_ASSERT(common_speculative_n_max(chain.get()) == 8);
        GGML_ASSERT(propose(chain.get(), llama_tokens(64, 42), 42) == llama_tokens(8, 42));
        GGML_ASSERT(propose(chain.get(), llama_tokens(5, 42), 42, 8).size() == (size_t) limit);
    }
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto spec = make_drafter(8);
    const bool coq = strcmp(argv[1], "--coq") == 0;
    test_hyperword_limits();
    test_packing();
    test_corpus();
    test_corpus_random();
    test_cache();
    test_prompts(spec.get(), coq);
    test_fields(coq);
    test_sources(coq);
    test_prompt_sources();
    test_edits(coq);
    if (coq) {
        return 0;
    }
    test_source_feedback();
    test_field_feedback();
    test_consensus();
    test_incremental();
    test_warmup();
    test_adaptive();

    const llama_tokens repeated(32, 0);
    GGML_ASSERT(propose(spec.get(), repeated, 0, 1) == llama_tokens{0});
    GGML_ASSERT(propose(spec.get(), repeated, 0, 0).empty());
    GGML_ASSERT(propose(spec.get(), repeated, LLAMA_TOKEN_NULL).empty());
    GGML_ASSERT(propose(spec.get(), {0, 0, 0, 0, LLAMA_TOKEN_NULL, 0}, 0).empty());
    GGML_ASSERT(propose(spec.get(), {}, 0).empty());
    GGML_ASSERT(propose(spec.get(), {0, 1, 2, 3}, 4).empty());
    GGML_ASSERT(propose(make_drafter(0).get(), repeated, 0).empty());
    GGML_ASSERT(common_speculative_n_max(make_drafter(10000).get()) == 512);
    llama_tokens shifted = repeated;
    shifted.insert(shifted.end(), 512, 7);
    GGML_ASSERT(propose(spec.get(), shifted, 7) == llama_tokens(8, 7));

    llama_backend_init();
    test_target(spec.get(), argv[1]);
    test_mtp_tail(argv[1]);
    llama_backend_free();
    return 0;
}
