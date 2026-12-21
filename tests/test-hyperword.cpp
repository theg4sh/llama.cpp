#include "common.h"
#include "hyperword.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

static common_speculative_ptr make_drafter(int32_t limit) {
    common_params_speculative params;
    params.types       = common_speculative_types_from_names({"hyperword"});
    params.draft.n_max = limit;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(spec && common_speculative_n_max(spec.get()) == common_speculative_n_max(&params));
    GGML_ASSERT(common_speculative_type_name_str(params.types) == "hyperword");
    return spec;
}

static llama_tokens propose(common_speculative * spec, const llama_tokens & prompt, llama_token last, int32_t limit = -1) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, 0);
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
            printf("Example clip%d : draft [2;2] ", limit);
            print_list(repeated);
            printf(" %d = ", limit);
            print_list(propose(spec, repeated, 2, limit));
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
    }
    fprintf(stderr, "%d drafts over %d binary cases\n", hits, cases);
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
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto spec = make_drafter(8);
    const bool coq = strcmp(argv[1], "--coq") == 0;
    test_packing();
    test_prompts(spec.get(), coq);
    if (coq) {
        return 0;
    }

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
    llama_backend_free();
    return 0;
}
