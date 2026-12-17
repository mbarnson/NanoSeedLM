// engine/engine_ml5.h - included before engine_api.h: its names become the Mistral Large 5 adapter's (engine/ml5_api.c), so
// one binary can hold it beside the MoVA engine.
#define Eng M5Api
#define eng_open m5_eng_open
#define eng_close m5_eng_close
#define eng_describe m5_eng_describe
#define eng_vocab m5_eng_vocab
#define eng_mem m5_eng_mem
#define eng_prefill m5_eng_prefill
#define eng_prefill_cached m5_eng_prefill_cached
#define eng_prefill_begin m5_eng_prefill_begin
#define eng_prefill_next m5_eng_prefill_next
#define eng_rewind m5_eng_rewind
#define eng_fork m5_eng_fork
#define eng_free m5_eng_free
#define eng_len m5_eng_len
#define eng_generate m5_eng_generate
#define eng_generate_pick m5_eng_generate_pick
#define eng_draft_sampling m5_eng_draft_sampling
#define eng_step m5_eng_step
#define eng_push m5_eng_push
#define eng_step_batch m5_eng_step_batch
#define eng_kv_bytes m5_eng_kv_bytes
#define eng_kv_read m5_eng_kv_read
#define eng_kv_write m5_eng_kv_write
#define eng_score m5_eng_score
