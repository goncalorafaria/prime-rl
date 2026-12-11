"""Text projections for the file archive. Training operates on the original episode."""

NODE_FIELDS = {"message", "parent", "semantic_parents", "sampled", "timestamp", "tools"}
TOKEN_FIELDS = {
    "token_ids", "mask", "is_content", "logprobs", "reference_logprobs", "trainer_logprobs",
    "advantages", "entropies", "loss_weights", "sampler_head_ids", "sampler_head_logprobs",
    "sampling_mask", "routed_experts", "multi_modal_data",
}
OMIT_TRACE = {
    "nodes": {"__all__": TOKEN_FIELDS},
    "info": {"tmax": {"events", "terminal"}},
    "request_rewrites": True,
    "response_rewrites": True,
}


def chat_events(info):
    return [e for e in info.get("events", ()) if e.get("event") in {"message", "inbox_read"}]


def text_record(episode):
    record = episode.model_dump(
        mode="json", exclude={"traces": {"__all__": OMIT_TRACE}}, exclude_none=True
    )
    for trace, saved in zip(episode.traces, record["traces"]):
        if "tmax" in trace.info:
            saved["info"]["tmax"]["events"] = chat_events(trace.info["tmax"])
            terminal = trace.info["tmax"].get("terminal") or {}
            saved["info"]["tmax"]["terminal"] = {
                key: value for key, value in terminal.items() if isinstance(value, (int, float, bool))
            }
    return record


def text_delta(delta):
    result = {k: v for k, v in delta.items()
              if k not in {"routing_repairs", "request_rewrites", "response_rewrites"}}
    if "nodes" in result:
        result["nodes"] = [{k: v for k, v in node.items() if k in NODE_FIELDS}
                           for node in result["nodes"]]
    fields = result.get("set", {})
    info = fields.get("info", {})
    if "tmax" in info:
        facts = info["tmax"]
        compact = {k: v for k, v in facts.items() if k not in {"events", "terminal"}}
        compact["events"] = chat_events(facts)
        result["set"] = {**fields, "info": {**info, "tmax": compact}}
    return result
