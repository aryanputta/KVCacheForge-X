# Workloads

Put real trace files here. The platform expects JSONL or CSV with the fields:

- `request_id`
- `arrived_at_ms`
- `prefix_id`
- `prompt_tokens`
- `decode_tokens`
- `tenant`
- `priority`
- `sla_ms`
- `streaming`

Recommended files:

- `sharegpt_trace.jsonl`
- `coding_assistant_trace.jsonl`
- `enterprise_doc_qa_trace.jsonl`
- `conversation_memory_trace.jsonl`
- `burst_storm_trace.jsonl`

These are not bundled on purpose. The repo is designed to stay aligned with the real-data rule.

