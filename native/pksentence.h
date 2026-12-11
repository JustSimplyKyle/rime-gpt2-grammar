/* C ABI around Project Key's character-level GPT-2 sentence model (core/engine/SentenceModel). */
#ifndef PKSENTENCE_H_
#define PKSENTENCE_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pk_model pk_model;

/* Maps a PKSM0001/PKSM0002 file (Project Key's sentence.bin). NULL when it cannot be read. */
pk_model* pk_load(const char* path);
void pk_free(pk_model* model);

/* Tokens the model reads at most, the start token included. */
int pk_context(const pk_model* model);

/* log10 P(before + sentence, then its end) for each UTF-8 sentence, into out[0..n).
 *
 * `before` is the text already written (may be NULL). Like Project Key's Composer::setTextBefore, its last 62 Han
 * characters are kept, soft punctuation (，、「」…) is skipped and any other non-Han text marks a sentence break.
 * Its share of the score is the same for every sentence of one call, so only differences within a call matter.
 *
 * out[i] is NaN when sentence i is empty or has a character outside the model's vocabulary.
 * Returns how many sentences were scored, or -1 on bad arguments. */
int pk_score(pk_model* model, const char* before, const char* const* sentences, size_t n, double* out);

/* Between compositions: keeps the cache nodes the last call read and frees the rest. */
void pk_trim(pk_model* model);

#ifdef __cplusplus
}
#endif

#endif /* PKSENTENCE_H_ */
